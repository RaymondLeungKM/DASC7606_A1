import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """
    A simple CNN architecture for image classification
    """

    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        # Convolutional layers: progressively increase number of filters (3 -> 32 -> 64 -> 128)
        # 3x3 kernels with padding=1 maintain spatial dimensions before pooling
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)  # 2x2 pooling reduces spatial dimensions by half
        # Fully connected layers: flatten feature maps and classify
        self.fc1 = nn.Linear(128 * 4 * 4, 512)  # 128 channels * 4x4 spatial resolution
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)  # Dropout for regularization

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

class BasicBlock(nn.Module):
    """Basic Block for ResNet."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# --- Start of ResNet18 ---
class ResNet(nn.Module):
    """ResNet model from scratch."""
    def __init__(self, block, num_blocks, num_classes=100):
        super(ResNet, self).__init__()
        self.in_planes = 64

        # Initial convolution for CIFAR-100 (32x32 images)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def ResNet18(num_classes):
    """Creates a ResNet-18 model."""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

# def create_model(num_classes, device):
#     """Create and initialize the model"""
#     # Using a ResNet-18 architecture built from scratch
#     model = ResNet18(num_classes=num_classes)
#     model = model.to(device)
#     return model

# --- Start of EfficientNetV2-S Implementation ---

class SiLU(nn.Module):
    """Custom SiLU (Swish) activation function."""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)

def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class DropPath(nn.Module):
    """
    DropPath (Stochastic Depth) per sample.
    If dropped: returns identity x (no residual contribution).
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob

class FusedMBConv(nn.Module):
    """Fused-MBConv block used in the early stages of EfficientNetV2."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, se_ratio=0.25, drop_path=0.0):
        super().__init__()
        self.stride = stride
        self.use_res_connect = (stride == 1 and in_channels == out_channels)
        expanded_channels = _make_divisible(in_channels * expand_ratio, 8)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, expanded_channels, kernel_size, stride=stride, padding=kernel_size//2, bias=False),
            nn.BatchNorm2d(expanded_channels),
            SiLU(),
            nn.Conv2d(expanded_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        if self.use_res_connect:
            out = x + self.drop_path(out)
        return out
    
class SqueezeExcitation(nn.Module):
    # ensure this exists; unchanged if already defined
    def __init__(self, in_ch, squeeze_ch):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, squeeze_ch, 1),
            nn.SiLU(),
            nn.Conv2d(squeeze_ch, in_ch, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(x)

class MBConv(nn.Module):
    """Standard MBConv block with Squeeze-and-Excitation."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, se_ratio=0.25, drop_path=0.0):
        super().__init__()
        self.stride = stride
        self.use_res_connect = (stride == 1 and in_channels == out_channels)
        expanded_channels = _make_divisible(in_channels * expand_ratio, 8)

        self.has_expand = expand_ratio != 1
        if self.has_expand:
            self.expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, expanded_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(expanded_channels),
                SiLU()
            )
        else:
            expanded_channels = in_channels  # no expansion

        self.dw_conv = nn.Sequential(
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size, stride=stride,
                      padding=kernel_size//2, groups=expanded_channels, bias=False),
            nn.BatchNorm2d(expanded_channels),
            SiLU()
        )
        self.se = SqueezeExcitation(expanded_channels, _make_divisible(in_channels * se_ratio, 8))
        self.project_conv = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        if self.has_expand:
            x = self.expand_conv(x)
        x = self.dw_conv(x)
        x = self.se(x)
        x = self.project_conv(x)
        if self.use_res_connect:
            x = residual + self.drop_path(x)
        return x

class EfficientNetV2_M(nn.Module):
    """EfficientNetV2-M adapted for CIFAR-100 (32x32 input)."""
    def __init__(self, num_classes=100, drop_rate=0.3, drop_path_rate=0.2):
        super().__init__()
        # [block_type, repeats, kernel, stride, out_c, expand_ratio]
        config = [
            [0, 3, 3, 1, 24, 1],    # Fused-MBConv
            [0, 5, 3, 2, 48, 4],
            [0, 5, 3, 2, 80, 4],
            [1, 7, 3, 2, 160, 4],   # MBConv
            [1, 14, 3, 1, 176, 6],
            [1, 18, 3, 2, 304, 6],
            [1, 5, 3, 1, 512, 6],
        ]
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=1, padding=1, bias=False),  # stride=1 for CIFAR
            nn.BatchNorm2d(24),
            SiLU()
        )

        layers = []
        in_channels = 24
        total_blocks = sum(r for _, r, *_ in config)
        block_idx = 0

        def get_drop_path(idx):
            if drop_path_rate == 0.0:
                return 0.0
            return drop_path_rate * idx / (total_blocks - 1)

        for block_type, repeats, kernel, stride, out_c, expand_ratio in config:
            for i in range(repeats):
                current_stride = stride if i == 0 else 1
                current_in = in_channels
                dp = get_drop_path(block_idx)
                if block_type == 0:
                    block = FusedMBConv(current_in, out_c, kernel, current_stride, expand_ratio, drop_path=dp)
                else:
                    block = MBConv(current_in, out_c, kernel, current_stride, expand_ratio, drop_path=dp)
                layers.append(block)
                in_channels = out_c
                block_idx += 1

        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            SiLU()
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(1280, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="linear")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.head(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

def efficientnetv2_m(num_classes=100):
    return EfficientNetV2_M(num_classes=num_classes, drop_rate=0.3, drop_path_rate=0.2)

def create_model(num_classes, device):
    model = EfficientNetV2_M(num_classes=num_classes)
    return model.to(device)