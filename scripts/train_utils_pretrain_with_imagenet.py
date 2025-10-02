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
from copy import deepcopy
import torch.nn.functional as F

seed = 42;
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); 
if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def _seed_worker(worker_id):
    wseed = seed + worker_id
    np.random.seed(wseed)
    random.seed(wseed)

## ---------------------------------------------------------------------
# Auto-pretrain control (edit these defaults as needed)
AUTO_PRETRAIN = True
IMAGENET_DIR = "data/imagenet"   # set to your ImageNet-1k root (folders: train/val) if different
PRETRAIN_EPOCHS = 50
PRETRAIN_BATCH = 128        # was 256 -> safer default
PRETRAIN_LR = 3e-3
PRETRAIN_WD = 1e-4
PRETRAIN_NUM_WORKERS = 4    # was 8 -> safer default

import urllib.request
import zipfile
import shutil
from pathlib import Path

def download_and_prepare_tiny_imagenet(dest_root: str = "data/imagenet",
                                       url: str = "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
                                       force: bool = False):
    """
    Download Tiny-ImageNet (tiny-imagenet-200.zip) and prepare train/val folders
    under dest_root/train and dest_root/val in the ImageFolder layout.
    - dest_root: target folder that will contain 'train' and 'val' subfolders
    - force: re-download and re-prepare even if dest_root/train and dest_root/val exist
    Returns path to dest_root.
    """
    dest_root = os.path.abspath(dest_root)
    train_dir = os.path.join(dest_root, "train")
    val_dir = os.path.join(dest_root, "val")

    if (os.path.isdir(train_dir) and os.path.isdir(val_dir)) and not force:
        print(f"[download_tiny_imagenet] Tiny-ImageNet already present at {dest_root}; skipping download")
        return dest_root

    os.makedirs(dest_root, exist_ok=True)
    zip_path = os.path.join(dest_root, "tiny-imagenet-200.zip")
    extracted_base = os.path.join(dest_root, "tiny-imagenet-200")

    print(f"[download_tiny_imagenet] Downloading Tiny-ImageNet -> {zip_path}")
    try:
        urllib.request.urlretrieve(url, zip_path)
    except Exception as e:
        raise RuntimeError(f"Failed to download Tiny-ImageNet from {url}: {e}")

    print(f"[download_tiny_imagenet] Extracting {zip_path} ...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(dest_root)
    except Exception as e:
        raise RuntimeError(f"Failed to extract {zip_path}: {e}")

    # The zip extracts to dest_root/tiny-imagenet-200
    if not os.path.isdir(extracted_base):
        # maybe different layout; try to find extracted folder
        candidates = [p for p in Path(dest_root).iterdir() if p.is_dir() and "tiny" in p.name.lower()]
        if candidates:
            extracted_base = str(candidates[0])
        else:
            raise RuntimeError(f"Expected extracted folder tiny-imagenet-200 under {dest_root}, not found")

    # Move / copy train directory
    src_train = os.path.join(extracted_base, "train")
    if not os.path.isdir(src_train):
        raise RuntimeError(f"Expected train folder in extracted Tiny-ImageNet at {src_train}")
    # If target train exists and force, remove then move
    if os.path.isdir(train_dir):
        if force:
            shutil.rmtree(train_dir)
        else:
            print(f"[download_tiny_imagenet] train folder already exists at {train_dir}")
    shutil.move(src_train, train_dir)

    # Prepare validation: images are under extracted_base/val/images and mapping in val_annotations.txt
    src_val = os.path.join(extracted_base, "val")
    src_val_images = os.path.join(src_val, "images")
    val_annotations = os.path.join(src_val, "val_annotations.txt")
    if not (os.path.isdir(src_val_images) and os.path.isfile(val_annotations)):
        raise RuntimeError(f"Expected val/images and val_annotations.txt under {src_val}")

    # create dest val root
    if os.path.isdir(val_dir):
        if force:
            shutil.rmtree(val_dir)
        else:
            print(f"[download_tiny_imagenet] val folder already exists at {val_dir}")
    os.makedirs(val_dir, exist_ok=True)

    # parse annotations and move images into per-class subfolders
    with open(val_annotations, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                img_name, wnid = parts[0], parts[1]
                cls_dir = os.path.join(val_dir, wnid)
                os.makedirs(cls_dir, exist_ok=True)
                src_img = os.path.join(src_val_images, img_name)
                dst_img = os.path.join(cls_dir, img_name)
                if os.path.isfile(src_img):
                    shutil.move(src_img, dst_img)
                else:
                    # if image missing, continue
                    print(f"[download_tiny_imagenet] Warning: expected {src_img} not found")

    # cleanup: remove leftover extracted val folder (images moved), and zip file and base folder if empty
    # remove any empty directories left in extracted_base
    try:
        # remove extracted_base if empty
        if os.path.isdir(extracted_base) and not any(Path(extracted_base).iterdir()):
            shutil.rmtree(extracted_base)
    except Exception:
        pass

    # remove downloaded zip to save space
    try:
        os.remove(zip_path)
    except Exception:
        pass

    print(f"[download_tiny_imagenet] Tiny-ImageNet prepared at {dest_root}")
    return dest_root

if AUTO_PRETRAIN and not os.path.isdir(IMAGENET_DIR):
    try:
        print(f"[train_utils] IMAGENET_DIR '{IMAGENET_DIR}' not found — attempting to download Tiny-ImageNet")
        download_and_prepare_tiny_imagenet(dest_root=IMAGENET_DIR, url="http://cs231n.stanford.edu/tiny-imagenet-200.zip", force=False)
        if not os.path.isdir(os.path.join(IMAGENET_DIR, "train")) or not os.path.isdir(os.path.join(IMAGENET_DIR, "val")):
            print(f"[train_utils] Download completed but expected train/val not found under {IMAGENET_DIR}; disabling AUTO_PRETRAIN")
            AUTO_PRETRAIN = False
        else:
            print(f"[train_utils] Tiny-ImageNet prepared at {IMAGENET_DIR}; AUTO_PRETRAIN remains enabled")
    except Exception as e:
        print(f"[train_utils] Failed to download/prepare Tiny-ImageNet: {e}\nDisabling AUTO_PRETRAIN.")
        AUTO_PRETRAIN = False

def _build_imagenet_loaders(imagenet_root, batch_size=256, num_workers=8, seed=42):
    """
    Build Tiny-ImageNet train/val loaders using torchvision.datasets.ImageFolder.
    Expects imagenet_root to contain 'train' and 'val' directories with per-class subfolders.
    Images are resized/cropped to 32x32 to match your CIFAR-style model input.
    """
    train_dir = os.path.join(imagenet_root, "train")
    val_dir = os.path.join(imagenet_root, "val")

    interp = v2.InterpolationMode.BICUBIC  # or v2.InterpolationMode.LANCZOS for sharper upsampling
    train_transform = v2.Compose([
        v2.RandomResizedCrop(128, interpolation=interp),
        v2.RandomHorizontalFlip(),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    val_transform = v2.Compose([
        v2.Resize(144, interpolation=interp, antialias=True),
        v2.CenterCrop(128),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    if not (os.path.isdir(train_dir) and os.path.isdir(val_dir)):
        raise RuntimeError(
            "Tiny-ImageNet train/val folders not found under '{root}'.\n"
            "Expected layout:\n"
            "  <imagenet_root>/train/<class_folder>/*.JPEG\n"
            "  <imagenet_root>/val/<class_folder>/*.JPEG\n\n"
            "Prepare Tiny-ImageNet manually (download from Tiny-ImageNet source) and set IMAGENET_DIR accordingly."
        )

    train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
    val_ds = datasets.ImageFolder(val_dir, transform=val_transform)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            worker_init_fn=_seed_worker, generator=g)
    return train_loader, val_loader

def _set_temporary_imagenet_head(model, num_imagenet_classes=1000, device=None):
    """
    Replace model.classifier with an ImageNet head and return original head for restoration.
    Works for common patterns where model.classifier is nn.Linear or nn.Sequential.
    """
    orig_head = None
    if hasattr(model, "classifier"):
        orig_head = copy.deepcopy(model.classifier)
    else:
        # fallback: try attribute named "head"
        if hasattr(model, "head"):
            orig_head = copy.deepcopy(model.head)
            # we will replace head in-place and later restore to .head
            # mark which attr we replaced
            model._tmp_head_attr = "head"
        else:
            raise AttributeError("Model has no .classifier or .head attribute to replace for pretraining")

    # Insert identity to probe feature dim
    # Temporarily set classifier -> Identity to run a dummy forward and get feature dim
    model_classifier_backup = model.classifier if hasattr(model, "classifier") else None
    model_head_backup = model.head if hasattr(model, "head") else None

    # Use classifier attr if present, else head attr
    attr = "classifier" if hasattr(model, "classifier") else "head"
    setattr(model, attr, nn.Identity())
    model.to(device)
    model.eval()
    with torch.no_grad():
        # dummy input sized to your CIFAR-style model (32x32), not 224x224
        x = torch.zeros(1, 3, 128, 128, device=device)
        try:
            feat = model(x)
        except Exception as e:
            # restore and re-raise with context
            setattr(model, attr, model_classifier_backup if attr == "classifier" else model_head_backup)
            raise RuntimeError(f"Unable to run dummy forward to infer feature dim: {e}")
    if isinstance(feat, torch.Tensor):
        feat_dim = feat.shape[1]
    else:
        # assume tuple (feat, logits) pattern
        feat_dim = feat[0].shape[1]

    # create new linear head for ImageNet
    imagenet_head = nn.Linear(feat_dim, num_imagenet_classes)
    # initialize head
    nn.init.normal_(imagenet_head.weight, 0, 0.02)
    if imagenet_head.bias is not None:
        nn.init.zeros_(imagenet_head.bias)

    # If we replaced "classifier" (typical simple models), the linear can be used directly.
    # If we replaced "head" (e.g. EfficientNet-style head that expects a feature map),
    # wrap the linear with pooling+flatten so the new head accepts the feature map shape.
    if attr == "classifier":
        new_head = imagenet_head
    else:
        new_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            imagenet_head
        )

    setattr(model, attr, new_head)
    model.to(device)
    model.train()
    return orig_head, attr

def pretrain_on_imagenet_once(model, imagenet_root=IMAGENET_DIR, device="cuda", epochs=PRETRAIN_EPOCHS,
                              batch_size=PRETRAIN_BATCH, lr=PRETRAIN_LR, weight_decay=PRETRAIN_WD,
                              num_workers=PRETRAIN_NUM_WORKERS):
    """
    One-shot ImageNet pretraining. Replaces the model head with a temporary 1000-way head,
    trains for `epochs`, then restores the original head. Backbone weights remain updated.
    """
    train_loader, val_loader = _build_imagenet_loaders(imagenet_root, batch_size=batch_size, num_workers=num_workers)

    # prepare temporary head and remember original
    orig_head, head_attr = _set_temporary_imagenet_head(model, num_imagenet_classes=1000, device=device)

    # optimizer / scheduler for pretraining (independent)
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 1 or name.endswith(".bias"):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optim_tmp = optim.AdamW([
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ], lr=lr)


    # optional EMA for pretraining stage (keeps independent shadow if desired)
    try:
        optim_tmp.ema = EMA(model, decay=0.999, device=device)
        optim_tmp.ema.set(model)
    except Exception:
        optim_tmp.ema = None


    scheduler_tmp = optim.lr_scheduler.CosineAnnealingLR(optim_tmp, T_max=max(1, epochs), eta_min=lr * 0.02)
    criterion_tmp = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler() if torch.cuda.is_available() else None

    print(f"[pretrain_on_imagenet_once] Starting ImageNet pretraining for {epochs} epochs on {imagenet_root}")
    model.train()
    for e in range(epochs):
        running_loss = 0.0
        total = 0
        correct = 0
        pbar = tqdm(train_loader, desc=f"ImageNet Pretrain Epoch {e+1}/{epochs}", leave=False)
        is_cuda = _is_cuda(device)
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optim_tmp.zero_grad()
            with torch.amp.autocast(device_type="cuda", enabled=is_cuda):
                outputs = model(inputs)
                loss = criterion_tmp(outputs, targets)

            if scaler is not None:
                scaler.scale(loss).backward()
                try:
                    scaler.unscale_(optim_tmp)
                except RuntimeError:
                    # GradScaler.unscale_() may have been called earlier in this step;
                    # ignore and proceed to clipping / step handling.
                    pass
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optim_tmp)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optim_tmp.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{100.*correct/total:.2f}%"})

        scheduler_tmp.step()

        # quick val after each epoch
        val_loss = 0.0
        val_total = 0
        val_correct = 0
        model.eval()
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                # Disable autocast in validation to reduce risk of fp16 NaNs
                outputs = model(inputs)
                loss = criterion_tmp(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(targets).sum().item()
                val_total += targets.size(0)
        model.train()
        print(f"[pretrain] Epoch {e+1}/{epochs}  train_loss={running_loss/total:.4f} train_acc={100.*correct/total:.2f}%  val_loss={val_loss/val_total:.4f} val_acc={100.*val_correct/val_total:.2f}%")

    # restore original head
    if head_attr == "classifier":
        setattr(model, "classifier", orig_head)
    else:
        setattr(model, "head", orig_head)
    model.to(device)
    print("[pretrain_on_imagenet_once] Pretraining complete; restored original classifier/head. Backbone weights retained.")
    
    # Optional BN reset: detect and repair NaN / Inf running stats
    bn_reset_count = 0
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            rm, rv = m.running_mean, m.running_var
            if torch.isnan(rm).any() or torch.isinf(rm).any() or \
               torch.isnan(rv).any() or torch.isinf(rv).any():
                rm.data.zero_()
                rv.data.fill_(1.0)
                if m.num_batches_tracked is not None:
                    m.num_batches_tracked.zero_()
                bn_reset_count += 1
    if bn_reset_count > 0:
        print(f"[pretrain_on_imagenet_once] Reset {bn_reset_count} BatchNorm layer stats due to NaN/Inf.")

    # -----------------------
    # Save pretrained checkpoint (full + backbone-only)
    # -----------------------
    try:
        save_path = os.path.join(IMAGENET_DIR, "pretrained_tiny_imagenet.pth")
        full_sd = model.state_dict()
        # exclude obvious head keys for backbone-only dict
        backbone_sd = {k: v for k, v in full_sd.items()
                       if not (k.startswith("classifier") or k.startswith("head") or ".classifier" in k or ".head" in k)}
        torch.save({"model_state": full_sd, "backbone_state": backbone_sd, "imagenet_epochs": epochs}, save_path)
        print(f"[pretrain_on_imagenet_once] Saved pretrained checkpoint to: {save_path}")
    except Exception as e:
        print(f"[pretrain_on_imagenet_once] Failed to save pretrained checkpoint: {e}")

def load_pretrained_backbone(model: nn.Module, checkpoint_path: str, exclude_head: bool = True):
    """
    Load pretrained weights saved by pretrain_on_imagenet_once.
    Filters keys to matching names/shapes and optionally excludes head params.
    Returns number of loaded parameters.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint {checkpoint_path} not found")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = ckpt.get("backbone_state", ckpt.get("model_state", ckpt))
    model_sd = model.state_dict()
    # keep only matching keys/shapes
    filtered = {k: v for k, v in sd.items() if k in model_sd and model_sd[k].shape == v.shape}
    if exclude_head:
        filtered = {k: v for k, v in filtered.items()
                    if not (k.startswith("classifier") or k.startswith("head") or ".classifier" in k or ".head" in k)}
    model.load_state_dict(filtered, strict=False)
    print(f"[load_pretrained_backbone] Loaded {len(filtered)} params from {checkpoint_path}")
    return len(filtered)

def maybe_load_pretrained_backbone(model: nn.Module,
                                  checkpoint_path: str = None,
                                  exclude_head: bool = True,
                                  disable_auto_pretrain: bool = True,
                                  device: str = None):
    """
    If a pretrained checkpoint exists, load backbone weights into `model` and
    optionally disable AUTO_PRETRAIN so the tiny-ImageNet pretraining step is skipped.

    Returns:
      loaded_count (int) number of parameters loaded, or 0 if no checkpoint found.
    """
    global AUTO_PRETRAIN
    if checkpoint_path is None:
        checkpoint_path = os.path.join(IMAGENET_DIR, "pretrained_tiny_imagenet.pth")
    if not os.path.isfile(checkpoint_path):
        return 0
    loaded = load_pretrained_backbone(model, checkpoint_path, exclude_head=exclude_head)
    if device is not None:
        model.to(device)
    # re-sync any EMA attached to model or optimizer
    if getattr(model, "ema", None) is not None:
        try:
            model.ema.set(model)
        except Exception:
            pass
    # disable auto pretrain if requested
    if disable_auto_pretrain:
        AUTO_PRETRAIN = False
    return loaded

## End pretrain on imagenet-1k
## ---------------------------------------------------------------------

def load_transforms():
    """
    Load the data transformations
    """
    interp = v2.InterpolationMode.BICUBIC
    return v2.Compose([
        v2.Resize((128, 128), interpolation=interp),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
        v2.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

def load_data(data_dir, batch_size, val_ratio: float = 0.1, seed: int = 42, num_workers: int = 4):
    """
    Load data and create a stratified train/validation split.
    Args:
        data_dir: Root directory with class subfolders.
        batch_size: Batch size.
        val_ratio: Fraction for validation (e.g. 0.1 for 10%).
        seed: RNG seed for reproducibility.
        num_workers: DataLoader workers.
    """
    # train_transforms = v2.Compose([
    #     v2.RandomCrop(32, padding=4, padding_mode='reflect'),
    #     v2.RandomHorizontalFlip(),
    #     v2.RandAugment(num_ops=2, magnitude=9),
    #     v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
    #     v2.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    #     v2.RandomErasing(p=0.15, scale=(0.02, 0.12), value=0),
    # ])
    interp = v2.InterpolationMode.BICUBIC
    # Resize / crop to 224x224 for upscaled training
    train_transforms = v2.Compose([
        v2.RandomResizedCrop(128, interpolation=interp),
        v2.RandomHorizontalFlip(),
        v2.RandAugment(num_ops=2, magnitude=9),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
        v2.Normalize((0.5071, 0.4867, 0.4408),
                     (0.2675, 0.2565, 0.2761)),
        # RandomErasing expects a tensor; apply after ToTensor (and optionally after Normalize)
        v2.RandomErasing(p=0.10, scale=(0.02, 0.20), value='random'),
    ])
    val_transforms = v2.Compose([
        # use antialiasing when down/upsampling for better quality
        v2.Resize(144, interpolation=interp, antialias=True),
        v2.CenterCrop(128),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
        v2.Normalize((0.5071, 0.4867, 0.4408),
                     (0.2675, 0.2565, 0.2761)),
    ])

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
    
class EMA(nn.Module):
    """Model Exponential Moving Average (reference-style, safe for model.state_dict())"""
    def __init__(self, model: nn.Module, decay: float = 0.9999, device=None):
        super().__init__()
        self.module = deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad = False
        self.decay = float(decay)
        self.num_updates = 0
        self._backup_state = None
        if device is not None:
            self.module.to(device)

    def _update(self, model: nn.Module, update_fn):
        with torch.no_grad():
            ema_sd = self.module.state_dict()
            model_sd = model.state_dict()
            for k in ema_sd.keys():
                ema_v = ema_sd[k]
                model_v = model_sd[k]
                ema_v.copy_(update_fn(ema_v, model_v))

    def update(self, model: nn.Module):
        self.num_updates += 1
        d = self.decay
        self._update(model, lambda e, m: d * e + (1.0 - d) * m)

    def set(self, model: nn.Module):
        self._update(model, lambda e, m: m)

    def copy_to(self, model: nn.Module):
        """Copy EMA weights into model (non-strict to tolerate head changes)."""
        self._backup_state = deepcopy(model.state_dict())
        ema_sd = self.module.state_dict()
        model_sd = model.state_dict()
        # Filter to matching keys & shapes
        filtered = {k: v for k, v in ema_sd.items() if k in model_sd and model_sd[k].shape == v.shape}
        missing = [k for k in model_sd.keys() if k not in filtered]
        unexpected = [k for k in ema_sd.keys() if k not in model_sd]
        if unexpected or missing:
            # Optional: print once (suppress noisy repeats)
            if not hasattr(self, "_warned_mismatch"):
                print(f"[EMA] Non-strict load (missing={len(missing)}, unexpected={len(unexpected)})")
                self._warned_mismatch = True
        model.load_state_dict(filtered, strict=False)

    def restore(self, model: nn.Module):
        """Restore original weights after copy_to."""
        if self._backup_state is not None:
            model.load_state_dict(self._backup_state, strict=False)
            self._backup_state = None

    # Preserve PyTorch state_dict interface to avoid TypeError
    def state_dict(self, destination=None, prefix='', keep_vars=False):
        return {
            "module": self.module.state_dict(destination=None, prefix='', keep_vars=keep_vars),
            "decay": self.decay,
            "num_updates": self.num_updates
        }

    def load_state_dict(self, state_dict, strict=True):
        inner = state_dict.get("module", state_dict)
        self.module.load_state_dict(inner, strict=strict)
        self.decay = state_dict.get("decay", self.decay)
        self.num_updates = state_dict.get("num_updates", self.num_updates)

class LabelSmoothing(nn.Module):
    def __init__(self, alpha: float = 0.1):
        super(LabelSmoothing, self).__init__()
        self.alpha = float(alpha)
        self.certainty = 1.0 - self.alpha
        self.criterion = nn.KLDivLoss(reduction='batchmean')

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        b, c = x.shape
        # build smoothed target on the correct device/dtype
        label = torch.full((b, c), self.alpha / (c - 1), device=y.device, dtype=x.dtype)
        label = label.scatter(1, y.unsqueeze(1), self.certainty)
        return self.criterion(F.log_softmax(x, dim=1), label)

def define_loss_and_optimizer(model: nn.Module, lr: float, weight_decay: float, 
                              total_epochs: int = 200, warmup_epochs: int = 10, label_smoothing: float = 0.10):
    if not model.training:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
        return criterion, None, None

    if label_smoothing and label_smoothing > 0.0:
        criterion = LabelSmoothing(alpha=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.0)

    decay_params = []
    no_decay_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad: 
            continue
        # identify final classifier/head params for separate LR
        if "classifier" in name or name.startswith("head"):
            head_params.append(p)
            continue
        if p.dim() == 1 or name.endswith(".bias"):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay, "lr": lr},
        {"params": no_decay_params, "weight_decay": 0.0, "lr": lr},
    ]
    if head_params:
        # give head slightly lower lr to avoid large early gradients after restore
        param_groups.append({"params": head_params, "weight_decay": weight_decay, "lr": lr * 0.5})

    optimizer = optim.AdamW(param_groups)

    # attach EMA for main training (can be tuned via decay)
    try:
        optimizer.ema = EMA(model, decay=0.999, device=next(model.parameters()).device)
        # ensure EMA starts from current weights
        optimizer.ema.set(model)
        # also expose on model for validate_epoch convenience
        model.ema = optimizer.ema
    except Exception:
        optimizer.ema = None
        model.ema = None

    # Proper warmup: start at 0 and linearly scale to target group lrs
    if warmup_epochs > 0:
        for g in optimizer.param_groups:
            g["_base_lr"] = g["lr"]
            g["lr"] = 0.0
    optimizer._warmup_epochs = warmup_epochs
    optimizer._epoch_idx = 0

    optimizer.scaler = torch.amp.GradScaler() if torch.cuda.is_available() else None

    base_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=lr * 0.02
    )
    scheduler = CosineAnnealingWrapper(base_scheduler)
    scheduler.warmup_epochs = warmup_epochs
    scheduler.current_epoch = 0
    scheduler.base_lr = lr
    scheduler.optimizer = optimizer
    return criterion, optimizer, scheduler

def make_random_mask(H, W):
    ratio = np.random.beta(1.0, 1.0)
    h, w = int(math.sqrt(1 - ratio) * H), int(math.sqrt(1 - ratio) * W)
    row, col = random.randint(0, H - h), random.randint(0, W - w)
    mask = torch.ones((H, W), dtype=torch.float32)
    mask[row:row + h, col:col + w] = 0.0
    ratio = 1 - (h * w) / (H * W)
    return mask, ratio


def cutmix(x, y):
    B, C, H, W = x.shape
    mask, ratio = make_random_mask(H, W)
    mask = mask.to(x.device)
    rand_idx = torch.randperm(B).to(x.device)
    mixed = mask * x + (1 - mask) * x[rand_idx]
    return mixed, y, y[rand_idx], ratio


def cutout(x, y):
    B, C, H, W = x.shape
    mask, ratio = make_random_mask(H, W)
    mask = mask.to(x.device)
    masked = mask * x
    return masked, y, ratio


def mixup(x, y):
    ratio = float(np.random.beta(1.0, 1.0))
    rand_idx = torch.randperm(x.size(0)).to(x.device)
    mixed = ratio * x + (1 - ratio) * x[rand_idx]
    return mixed, y, y[rand_idx], ratio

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

def _stable_mix_lambda(alpha: float):
    if alpha <= 0:
        return 1.0
    lam = np.random.beta(alpha, alpha)
    eps = 1e-4
    return float(min(1 - eps, max(eps, lam)))

# ---------------------------------------------------------------------
# Loss / augmentation helpers (PL-like compute_loss / compute_loss_eval)
def compute_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module,
                 augmentation: str = 'default'):
    """
    Reference-style API:
      returns (loss, y_hat)
    augmentation: one of ['default','mixup','cutmix','cutout']
    """
    if augmentation == 'default':
        return compute_loss_eval(model, x, y, criterion)

    if augmentation == 'mixup':
        x_mix, y1, y2, ratio = mixup(x, y)
        y_hat = model(x_mix)
        loss = criterion(y_hat, y1) * ratio + criterion(y_hat, y2) * (1 - ratio)
        return loss, y_hat

    if augmentation == 'cutmix':
        x_mix, y1, y2, ratio = cutmix(x, y)
        y_hat = model(x_mix)
        loss = criterion(y_hat, y1) * ratio + criterion(y_hat, y2) * (1 - ratio)
        return loss, y_hat

    if augmentation == 'cutout':
        x_masked, y_new, ratio = cutout(x, y)
        # treat like default (no target mixing)
        return compute_loss_eval(model, x_masked, y_new, criterion)

    # fallback
    return compute_loss_eval(model, x, y, criterion)

def compute_loss_eval(model: nn.Module, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module):
    y_hat = model(x)
    loss = criterion(y_hat, y)
    return loss, y_hat

def _find_bad_grads(model, max_report=5):
    bad = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad
        if torch.isnan(g).any() or torch.isinf(g).any():
            bad.append(name)
            if len(bad) >= max_report:
                break
    return bad

def train_epoch(model, dataloader, criterion, optimizer, device,
                total_epochs: int = 200, use_mixup=False, use_cutmix=True,
                mixup_alpha=1.0, cutmix_alpha=1.0, grad_clip_norm=1.0):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    epoch_idx = getattr(optimizer, "_epoch_idx", 0)
    is_cuda = _is_cuda(device)
    progress_bar = tqdm(dataloader, desc=f"Training (LR: {optimizer.param_groups[0]['lr']:.6f})", leave=False)

    # Warmup step
    if epoch_idx < getattr(optimizer, "_warmup_epochs", 0):
        w = optimizer._warmup_epochs
        scale = (epoch_idx + 1) / w
        for g in optimizer.param_groups:
            if "_base_lr" in g:
                g["lr"] = g["_base_lr"] * scale
        if epoch_idx + 1 == w:
            optimizer._warmup_done = True

    overflow_batches = 0

    for batch_i, (inputs, labels) in enumerate(progress_bar):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        warmup_done = getattr(optimizer, "_warmup_done", False)
        late_disable_epoch = int(0.85 * total_epochs)

        # schedule probability
        mix_prob = 0.0
        if warmup_done and epoch_idx < late_disable_epoch:
            mix_prob = _mix_prob(epoch_idx, total_epochs, start_ratio=0.05, full_ratio=0.20, max_p=0.5)
        apply_mix = (np.random.rand() < mix_prob)

        augmentation_mode = 'default'
        if apply_mix:
            if use_mixup and (not use_cutmix or np.random.rand() < 0.5):
                augmentation_mode = 'mixup'
            elif use_cutmix:
                augmentation_mode = 'cutmix'

        # Mixed precision forward
        # (Switch to bfloat16 if you want: dtype=torch.bfloat16)
        with torch.amp.autocast(device_type="cuda", enabled=is_cuda):
            loss, outputs = compute_loss(
                model, inputs, labels, criterion,
                augmentation=augmentation_mode
            )

        if not torch.isfinite(loss):
            # Skip this batch outright; scaler will adjust on next update
            print(f"[WARN] Non-finite loss at batch {batch_i}: {loss.item()}. Skipping batch.")
            overflow_batches += 1
            continue

        # Backward (scaled)
        optimizer.scaler.scale(loss).backward()

        # Unscale for clipping and gradient inspection
        try:
            optimizer.scaler.unscale_(optimizer)
        except RuntimeError:
            # already unscaled somewhere else; ignore
            pass

        # Gradient norm & stability check
        if grad_clip_norm > 0:
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            if not torch.isfinite(total_norm):
                bad = _find_bad_grads(model)
                print(f"[WARN] Non-finite grad norm (batch {batch_i}, norm={total_norm}). "
                      f"Skipping step. Bad grads: {bad}")
                overflow_batches += 1
                optimizer.zero_grad(set_to_none=True)
                # Tell scaler this step was skipped without stepping
                optimizer.scaler.update()
                continue

        # Optimizer step (GradScaler will skip if it detected overflow internally)
        optimizer.scaler.step(optimizer)
        optimizer.scaler.update()

        if getattr(optimizer, "ema", None) is not None:
            optimizer.ema.update(model)

        batch_loss = loss.item()
        running_loss += batch_loss * inputs.size(0)
        _, predicted = outputs.max(1)
        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

        progress_bar.set_postfix({
            "Loss": f"{batch_loss:.4f}",
            "Acc": f"{100. * correct_predictions / total_samples:.2f}%",
            "Ovfl": overflow_batches
        })

    optimizer._epoch_idx = epoch_idx + 1
    if overflow_batches > 0:
        print(f"[INFO] Epoch had {overflow_batches} skipped / overflow batches. "
              f"Consider: lower base LR, use bfloat16, or disable amp to confirm.")

    epoch_loss = running_loss / max(1, total_samples)
    epoch_acc = 100. * correct_predictions / max(1, total_samples)
    return epoch_loss, epoch_acc

# integrate into the existing train_epoch loop as a one-time pretrain hook
# ensure we set the flag before calling to avoid recursion
_orig_train_epoch = train_epoch
def train_epoch(model, dataloader, criterion, optimizer, device,
                total_epochs: int = 200, use_mixup=False, use_cutmix=True,
                mixup_alpha=1.0, cutmix_alpha=1.0, grad_clip_norm=1.0):
    # One-time ImageNet pretrain hook
    if AUTO_PRETRAIN and not getattr(optimizer, "_pretrain_done", False):
        # First try to load a saved pretrained backbone checkpoint to skip expensive pretraining
        checkpoint_path = os.path.join(IMAGENET_DIR, "pretrained_tiny_imagenet.pth")
        if os.path.isfile(checkpoint_path):
            try:
                loaded = maybe_load_pretrained_backbone(model, checkpoint_path, exclude_head=True, disable_auto_pretrain=True, device=device)
                if loaded:
                    optimizer._pretrain_done = True
                    print(f"[train_epoch] Loaded pretrained backbone ({loaded} params). Skipping tiny-ImageNet pretraining.")
                else:
                    print(f"[train_epoch] Found checkpoint but no parameters loaded; proceeding to pretrain.")
            except Exception as e:
                print(f"[train_epoch] Failed to load pretrained backbone ({checkpoint_path}): {e}. Will attempt pretraining.")
        # If no checkpoint loaded, perform pretraining if imagenet dir available
        if not getattr(optimizer, "_pretrain_done", False):
            optimizer._pretrain_done = True
            try:
                if os.path.isdir(IMAGENET_DIR):
                    pretrain_on_imagenet_once(model, imagenet_root=IMAGENET_DIR, device=device,
                                              epochs=PRETRAIN_EPOCHS, batch_size=PRETRAIN_BATCH,
                                              lr=PRETRAIN_LR, weight_decay=PRETRAIN_WD,
                                              num_workers=PRETRAIN_NUM_WORKERS)
                    # Re-sync EMA shadow to current model (head restored)
                    if getattr(optimizer, "ema", None) is not None:
                        optimizer.ema.set(model)
                else:
                    print(f"[train_epoch] AUTO_PRETRAIN enabled but IMAGENET_DIR '{IMAGENET_DIR}' not found. Skipping pretraining.")
            except Exception as e:
                optimizer._pretrain_done = False
                print(f"[train_epoch] pretrain_on_imagenet_once failed: {e}")
    return _orig_train_epoch(model, dataloader, criterion, optimizer, device,
                             total_epochs=total_epochs, use_mixup=use_mixup, use_cutmix=use_cutmix,
                             mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha, grad_clip_norm=grad_clip_norm)

def _detect_param_nans(model: nn.Module):
    bad = []
    for name, tensor in model.state_dict().items():
        if torch.isnan(tensor).any() or torch.isinf(tensor).any():
            bad.append(name)
    return bad

def _forward_with_checks(model, inputs, criterion, labels):
    outputs = model(inputs)
    if torch.isnan(outputs).any() or torch.isinf(outputs).any():
        return torch.tensor(float('nan'), device=outputs.device), outputs
    loss = criterion(outputs, labels)
    return loss, outputs

def validate_epoch(model, dataloader, criterion, device):
    """
    Safer validation:
      - Uses EMA.module directly if EMA exists (no partial state copy).
      - Disables autocast to avoid fp16 eval NaNs.
      - Skips batches producing NaN/Inf and reports them.
    """
    model_was_training = model.training
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    skipped_batches = 0

    all_preds = []
    all_targets = []

    is_cuda = _is_cuda(device)

    # Pick evaluation module (EMA shadow if present)
    ema_wrapper = getattr(model, "ema", None)
    eval_module = ema_wrapper.module if (ema_wrapper is not None) else model
    eval_module.eval()

    # Optional: detect NaNs in parameters before starting
    bad_params = _detect_param_nans(eval_module)
    if bad_params:
        print(f"[validate_epoch] WARNING: Found NaNs/Infs in {len(bad_params)} params (showing first 3): {bad_params[:3]}")

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Validation", leave=False)
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            # Disable autocast for robustness
            loss, outputs = _forward_with_checks(eval_module, inputs, criterion, labels)

            if not torch.isfinite(loss):
                skipped_batches += 1
                continue

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            c_this = predicted.eq(labels).sum().item()
            correct += c_this
            all_preds.append(predicted.cpu())
            all_targets.append(labels.cpu())

            progress_bar.set_postfix({
                "Loss": f"{(running_loss / max(1,total)):.4f}",
                "Acc": f"{100.0 * correct / max(1,total):.2f}%",
                "Skip": skipped_batches
            })

    if skipped_batches > 0:
        print(f"[validate_epoch] Skipped {skipped_batches} batches with NaN/Inf loss.")

    if total == 0:
        print("[validate_epoch] No valid batches—returning NaNs.")
        return float('nan'), float('nan')

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    # Macro F1
    y_true = torch.cat(all_targets)
    y_pred = torch.cat(all_preds)
    num_classes = int(y_true.max().item()) + 1 if y_true.numel() > 0 else 0
    if num_classes > 0:
        conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
        conf.index_put_((y_true, y_pred), torch.ones_like(y_true, dtype=torch.long), accumulate=True)
        tp = conf.diag()
        fp = conf.sum(0) - tp
        fn = conf.sum(1) - tp
        f1_per = (2 * tp) / (2 * tp + fp + fn + 1e-9)
        macro_f1 = f1_per.mean().item() * 100.0
    else:
        macro_f1 = 0.0
    print(f"Validation Macro F1: {macro_f1:.2f}%")

    if model_was_training:
        model.train()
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
