import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import copy
import numpy as np
import math
import random

seed = 42;
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); 
if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def _seed_worker(worker_id):
    wseed = seed + worker_id
    np.random.seed(wseed)
    random.seed(wseed)

def load_transforms():
    """
    Load the data transformations
    """
    return v2.Compose([
        # transforms.Resize((32, 32)),
        v2.ToTensor(),
        # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        v2.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    # interp = v2.InterpolationMode.BICUBIC
    # return v2.Compose([
    #     v2.Resize((224, 224), interpolation=interp),
    #     v2.ToTensor(),
    #     v2.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    # ])

def load_data(data_dir, batch_size, val_ratio: float = 0.05, seed: int = 42, num_workers: int = 4):
    """
    Load data and create a stratified train/validation split.
    Args:
        data_dir: Root directory with class subfolders.
        batch_size: Batch size.
        val_ratio: Fraction for validation (e.g. 0.1 for 10%).
        seed: RNG seed for reproducibility.
        num_workers: DataLoader workers.
    """
    train_transforms = v2.Compose([
        v2.RandomCrop(32, padding=4, padding_mode='reflect'),
        v2.RandomHorizontalFlip(),
        v2.RandAugment(num_ops=2, magnitude=9),
        v2.ToTensor(),
        v2.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        v2.RandomErasing(p=0.10, scale=(0.02, 0.20), value='random'),
    ])
    val_transforms = v2.Compose([
        v2.ToTensor(),
        v2.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    # interp = v2.InterpolationMode.BICUBIC
    # # Resize / crop to 224x224 for upscaled training
    # train_transforms = v2.Compose([
    #     v2.RandomResizedCrop(224, interpolation=interp),
    #     v2.RandomHorizontalFlip(),
    #     v2.RandAugment(num_ops=2, magnitude=9),
    #     v2.ToTensor(),
    #     v2.Normalize((0.5071, 0.4867, 0.4408),
    #                  (0.2675, 0.2565, 0.2761)),
    #     # RandomErasing expects a tensor; apply after ToTensor (and optionally after Normalize)
    #     v2.RandomErasing(p=0.10, scale=(0.02, 0.20), value='random'),
    # ])
    # val_transforms = v2.Compose([
    #     # use antialiasing when down/upsampling for better quality
    #     v2.Resize(256, interpolation=interp, antialias=True),
    #     v2.CenterCrop(224),
    #     v2.ToTensor(),
    #     v2.Normalize((0.5071, 0.4867, 0.4408),
    #                  (0.2675, 0.2565, 0.2761)),
    # ])

    full_dataset = datasets.ImageFolder(root=data_dir)
    targets = [y for _, y in full_dataset.samples]

    # Stratified split
    rng = np.random.RandomState(seed)
    class_indices = {}
    for idx, y in enumerate(targets):
        class_indices.setdefault(y, []).append(idx)

    val_indices, train_indices = [], []
    for y, idxs in class_indices.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_indices.extend(idxs[:n_val].tolist())
        train_indices.extend(idxs[n_val:].tolist())

    # Subsets with independent transform assignment
    train_subset = torch.utils.data.Subset(full_dataset, train_indices)
    val_subset = torch.utils.data.Subset(full_dataset, val_indices)

    # Clone dataset objects to attach transforms cleanly
    train_subset.dataset = copy.copy(full_dataset)
    train_subset.dataset.transform = train_transforms
    val_subset.dataset = copy.copy(full_dataset)
    val_subset.dataset.transform = val_transforms

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(train_subset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True, persistent_workers=(num_workers > 0),
                              worker_init_fn=_seed_worker, generator=generator)
    val_loader = DataLoader(val_subset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True, persistent_workers=(num_workers > 0),
                            worker_init_fn=_seed_worker, generator=generator)

    print(f"Dataset: {data_dir}")
    print(f"Total images: {len(full_dataset)} | Classes: {len(full_dataset.classes)}")
    print(f"Train: {len(train_subset)} | Val: {len(val_subset)} (val_ratio={val_ratio})")
    return train_loader, val_loader


# def define_loss_and_optimizer(model: nn.Module, lr: float, weight_decay: float):
#     """
#     Define the loss function and optimizer
#     This function is similar to the cell 3. Model Configuration in 04_model_training.ipynb
#     Args:
#         model: The model to train
#         lr: Learning rate
#         weight_decay: Weight decay
#     Returns:
#         criterion: The loss function
#         optimizer: The optimizer
#         scheduler: The scheduler
#     """
#     criterion = nn.CrossEntropyLoss()
#     # SGD with momentum is often a better choice for ResNet architectures.
#     optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
#     # CosineAnnealingLR is a more effective scheduler than ReduceLROnPlateau for training from scratch.
#     # We set T_max to the number of epochs you plan to train for. Let's assume 200 epochs for a good result.
#     scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
#     return criterion, optimizer, scheduler

class CosineAnnealingWrapper:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.warmup_epochs = 0
        self.current_epoch = 0
        self.base_lr = None
        self.optimizer = None

    def step(self, metric=None):
        if self.current_epoch < self.warmup_epochs:
            # Linear warmup
            scale = (self.current_epoch + 1) / self.warmup_epochs
            for g in self.optimizer.param_groups:
                g["lr"] = self.base_lr * scale
            if self.current_epoch + 1 == self.warmup_epochs:
                self.optimizer._warmup_done = True
        else:
            self.scheduler.step()
        self.current_epoch += 1

    def state_dict(self):
        return {
            "wrapped": self.scheduler.state_dict(),
            "current_epoch": self.current_epoch
        }

    def load_state_dict(self, sd):
        self.scheduler.load_state_dict(sd["wrapped"])
        self.current_epoch = sd.get("current_epoch", 0)

    def __getattr__(self, name):
        return getattr(self.scheduler, name)

def define_loss_and_optimizer(model: nn.Module, lr: float, weight_decay: float, 
                              total_epochs: int = 200, warmup_epochs: int = 5, label_smoothing: float = 0.00):
    """
    If model is already in eval mode (main.py does model.eval() before calling this in evaluate()),
    return evaluation criterion only (no label smoothing, no optimizer/scheduler).
    """
    if not model.training:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
        return criterion, None, None

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    # ...rest of unchanged optimizer setup...
    # (keep your existing code below)
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() == 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = optim.AdamW([
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ], lr=lr)
    initial_lr = lr / warmup_epochs if warmup_epochs > 0 else lr
    for g in optimizer.param_groups:
        g['lr'] = initial_lr
    optimizer.scaler = torch.cuda.amp.GradScaler()
    base_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs - warmup_epochs, eta_min=lr * 0.02
    )
    scheduler = CosineAnnealingWrapper(base_scheduler)
    scheduler.warmup_epochs = warmup_epochs
    scheduler.current_epoch = 0
    scheduler.base_lr = lr
    scheduler.optimizer = optimizer
    return criterion, optimizer, scheduler

def rand_bbox(size, lam):
    """Helper function for CutMix."""
    H = size[2] # Correct: Height is at index 2
    W = size[3] # Correct: Width is at index 3
    cut_rat = math.sqrt(1. - lam)
    cut_h = int(H * cut_rat)
    cut_w = int(W * cut_rat)

    # uniform
    cy = np.random.randint(H)
    cx = np.random.randint(W)

    y1 = np.clip(cy - cut_h // 2, 0, H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)

    return y1, x1, y2, x2

def _mix_prob(current_epoch, total_epochs, start_ratio=0.05, full_ratio=0.20, max_p=0.5):
    """Scales mix probability based on total epochs."""
    start_e = int(total_epochs * start_ratio)
    full_e = int(total_epochs * full_ratio)
    if current_epoch < start_e: return 0.0
    if current_epoch >= full_e: return max_p
    return max_p * (current_epoch - start_e) / (full_e - start_e)

def _is_cuda(device) -> bool:
    return (isinstance(device, torch.device) and device.type == "cuda") or \
           (isinstance(device, str) and device.startswith("cuda"))

def train_epoch(model, dataloader, criterion, optimizer, device,
                total_epochs: int = 200, use_mixup=False, use_cutmix=False, mixup_alpha=0.8, cutmix_alpha=0.8, grad_clip_norm=5.0):
    """
    Train the model for one epoch with optional MixUp and CutMix.
    """
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    epoch_idx = getattr(optimizer, "_epoch_idx", 0)
    p = _mix_prob(epoch_idx, total_epochs)
    
    # Get current learning rate for logging
    current_lr = optimizer.param_groups[0]['lr']
    
    progress_bar = tqdm(dataloader, desc=f"Training (LR: {current_lr:.6f})", leave=False)

    is_cuda = _is_cuda(device)

    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(device), labels.to(device)

        use_mixup_batch = False
        use_cutmix_batch = False
        
        # Only decide on mixing augmentations after the warmup phase
        warmup_done = getattr(optimizer, "_warmup_done", False)
        if warmup_done and np.random.rand() < p:
            r = np.random.rand(1)
            if use_mixup and use_cutmix:
                use_mixup_batch = r < 0.5
                use_cutmix_batch = not use_mixup_batch
            elif use_mixup:
                use_mixup_batch = True
            elif use_cutmix:
                use_cutmix_batch = True

        optimizer.zero_grad()
        
        # Use Automatic Mixed Precision (AMP)
        # with torch.cuda.amp.autocast(enabled=is_cuda):
        #     if use_mixup_batch and mixup_alpha > 0:
        #         # Apply MixUp
        #         lam = np.random.beta(mixup_alpha, mixup_alpha)
        #         rand_index = torch.randperm(inputs.size()[0]).to(device)
        #         target_a = labels
        #         target_b = labels[rand_index]
        #         mixed_inputs = lam * inputs + (1 - lam) * inputs[rand_index, :]
        #         outputs = model(mixed_inputs)
        #         loss = lam * criterion(outputs, target_a) + (1 - lam) * criterion(outputs, target_b)
            
        #     elif use_cutmix_batch and cutmix_alpha > 0:
        #         # Apply CutMix
        #         lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        #         rand_index = torch.randperm(inputs.size()[0]).to(device)
        #         target_a = labels
        #         target_b = labels[rand_index]
                
        #         y1, x1, y2, x2 = rand_bbox(inputs.size(), lam)
        #         inputs[:, :, y1:y2, x1:x2] = inputs[rand_index, :, y1:y2, x1:x2]
        #         lam = 1 - ((y2 - y1) * (x2 - x1) / (inputs.size()[-2] * inputs.size()[-1]))
                
        #         outputs = model(inputs)
        #         loss = criterion(outputs, target_a) * lam + criterion(outputs, target_b) * (1. - lam)

        #     else:
        #         # Standard training
        #         outputs = model(inputs)
        #         loss = criterion(outputs, labels)

        # Probability ramp for mixing; disable in final phase for sharpening
        epoch_idx = getattr(optimizer, "_epoch_idx", 0)
        warmup_done = getattr(optimizer, "_warmup_done", False)
        late_disable_epoch = int(0.85 * total_epochs)
        p = 0.0
        if warmup_done and epoch_idx < late_disable_epoch:
            p = _mix_prob(epoch_idx, total_epochs, start_ratio=0.05, full_ratio=0.20, max_p=0.6)

        apply_mix = np.random.rand() < p
        mix_active = False
        lam = 1.0
        target_a = labels
        target_b = None
        mix_method_used = "none"

        with torch.cuda.amp.autocast(enabled=is_cuda):
            if apply_mix:
                if apply_mix:
                    use_mixup_batch = use_mixup and use_cutmix and (np.random.rand() < 0.5) or (use_mixup and not use_cutmix)
                    use_cutmix_batch = use_cutmix and not use_mixup_batch

                    if use_mixup_batch and mixup_alpha > 0:
                        mix_method_used = "mixup"
                        lam = np.random.beta(mixup_alpha, mixup_alpha)
                        idx = torch.randperm(inputs.size(0), device=device)
                        target_b = labels[idx]
                        mixed_inputs = lam * inputs + (1 - lam) * inputs[idx]
                        outputs = model(mixed_inputs)
                        loss = lam * criterion(outputs, target_a) + (1 - lam) * criterion(outputs, target_b)
                        mix_active = True

                    elif use_cutmix_batch and cutmix_alpha > 0:
                        mix_method_used = "cutmix"
                        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
                        idx = torch.randperm(inputs.size(0), device=device)
                        target_b = labels[idx]
                        y1, x1, y2, x2 = rand_bbox(inputs.size(), lam)
                        inputs[:, :, y1:y2, x1:x2] = inputs[idx, :, y1:y2, x1:x2]
                        lam = 1 - ((y2 - y1) * (x2 - x1) / (inputs.size(-1) * inputs.size(-2)))
                        outputs = model(inputs)
                        loss = lam * criterion(outputs, target_a) + (1 - lam) * criterion(outputs, target_b)
                        mix_active = True
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

        optimizer.scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            optimizer.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.scaler.step(optimizer)
        optimizer.scaler.update()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total_samples += labels.size(0)

        if mix_active:
            # Weighted accuracy for mixed labels
            correct_a = (predicted == target_a).sum().item()
            correct_b = (predicted == target_b).sum().item()
            correct_predictions += lam * correct_a + (1 - lam) * correct_b
        else:
            correct_predictions += (predicted == labels).sum().item()

        progress_bar.set_postfix({
            "Loss": f"{loss.item():.4f}",
            "Acc": f"{100. * correct_predictions / total_samples:.2f}%",
            "Mix": f"{mix_method_used}:{lam:.2f}" if mix_active else "none"
        })

    optimizer._epoch_idx = epoch_idx + 1
    epoch_loss = running_loss / total_samples
    # Return accuracy as a percentage to be consistent with validate_epoch
    epoch_acc = 100. * correct_predictions / total_samples
    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device):
    """
    Validate the model.
    Prints macro F1 (percentage) instead of returning it.
    Returns:
        epoch_loss, epoch_acc (percent)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_targets = []

    is_cuda = _is_cuda(device)
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Validation", leave=False)
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            with torch.cuda.amp.autocast(enabled=is_cuda):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.append(predicted.cpu())
            all_targets.append(labels.cpu())

            progress_bar.set_postfix(
                {"Loss": f"{loss.item():.4f}", "Acc": f"{100.0 * correct / total:.2f}%"}
            )

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    # Macro F1
    y_true = torch.cat(all_targets)
    y_pred = torch.cat(all_preds)
    num_classes = int(y_true.max().item()) + 1
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
    conf.index_put_((y_true, y_pred), torch.ones_like(y_true, dtype=torch.long), accumulate=True)
    tp = conf.diag()
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    f1_per = (2 * tp) / (2 * tp + fp + fn + 1e-9)
    macro_f1 = f1_per.mean().item() * 100.0
    print(f"Validation Macro F1: {macro_f1:.2f}%")

    return epoch_loss, epoch_acc


def save_checkpoint(state, filename):
    """
    Save model checkpoint
    Args:
        state: Checkpoint state
        filename: Path to save checkpoint
    """
    torch.save(state, filename)


def load_checkpoint(filename, model, optimizer=None, scheduler=None):
    """
    Load model checkpoint
    Args:
        filename: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
    Returns:
        Checkpoint state
    """
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Checkpoint file {filename} not found")

    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint["state_dict"])

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    return checkpoint

def save_metrics(metrics: str, filename: str = "training_metrics.txt"):
    """
    Save training metrics to a file
    Args:
        metrics: Metrics string to save
        filename: Path to save metrics
    """
    with open(filename, 'w') as f:
        f.write(metrics)
