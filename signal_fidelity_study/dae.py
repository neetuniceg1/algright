"""Self-contained DAE architecture and training with best-checkpoint selection.

On real EEG there is no clean ground truth, so the DAE is trained by teacher
distillation: input = Raw (common-CAR reference), target = Bandpass+Notch
output. Finetuning uses a held-out validation split (from train only) and
restores the best validation checkpoint. Per-epoch train/val losses and the
best checkpoint are saved for reproducibility.
"""
import copy
import csv
import json
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from study_config import save_json


class DenoisingAutoencoder(nn.Module):
    """1D Conv/ConvTranspose DAE (matches ai_denoising/model.py architecture)."""

    def __init__(self, n_channels=64, n_samples=250, latent_dim=32):
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Conv1d(64, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16), nn.LeakyReLU(0.2),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv1d(16, latent_dim, kernel_size=1), nn.LeakyReLU(0.2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16), nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Conv1d(64, n_channels, kernel_size=1),
        )

    def forward(self, x):
        z = self.bottleneck(self.encoder(x))
        return self.decoder(z)[:, :, :x.shape[-1]]

    def encode(self, x):
        return self.bottleneck(self.encoder(x))


class ClassificationHead(nn.Module):
    def __init__(self, latent_dim, n_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(latent_dim, n_classes)

    def forward(self, z):
        return self.fc(self.pool(z).squeeze(-1))


def normalize_trials(data):
    means = data.mean(axis=-1, keepdims=True)
    stds = data.std(axis=-1, keepdims=True)
    stds = np.where(stds < 1e-10, 1.0, stds)
    return (data - means) / stds, means, stds


def denormalize_trials(data_norm, means, stds):
    return data_norm * stds + means


def model_config(model):
    return {
        "architecture": "1D Conv/ConvTranspose DenoisingAutoencoder",
        "n_channels": model.n_channels,
        "n_samples": model.n_samples,
        "latent_dim": model.latent_dim,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "encoder_layers": [f"{m.__class__.__name__}({getattr(m, 'kernel_size', '')})"
                           for m in model.encoder],
        "bottleneck_layers": [m.__class__.__name__ for m in model.bottleneck],
        "decoder_layers": [m.__class__.__name__ for m in model.decoder],
        "target_source": "teacher_distillation_bandpass_notch_output",
        "clean_ground_truth_available": False,
    }


def _write_loss_csv(path, train_losses, val_losses):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        for epoch, (tr, va) in enumerate(zip(train_losses, val_losses), 1):
            w.writerow([epoch, f"{tr:.8f}", f"{va:.8f}"])


def train_dae(X_input, X_target, config, run_dir, seed=42):
    """Train DAE on train-only data with internal train/val split.

    Returns (model, losses, val_losses, summary_dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    os.makedirs(run_dir, exist_ok=True)

    n_total = len(X_input)
    n_val = max(1, int(n_total * config.dae_val_split))
    n_val = min(n_val, n_total - 1) if n_total > 1 else 0
    idx = np.random.RandomState(seed).permutation(n_total)
    tr_idx, va_idx = (idx[n_val:], idx[:n_val]) if n_val else (idx, np.array([], int))

    inp_norm, means, stds = normalize_trials(X_input)
    tgt_norm = (X_target - means) / stds
    tr_loader = DataLoader(
        TensorDataset(torch.FloatTensor(inp_norm[tr_idx]),
                      torch.FloatTensor(tgt_norm[tr_idx])),
        batch_size=config.dae_batch_size, shuffle=True)
    va_loader = (DataLoader(
        TensorDataset(torch.FloatTensor(inp_norm[va_idx]),
                      torch.FloatTensor(tgt_norm[va_idx])),
        batch_size=config.dae_batch_size) if n_val else None)

    model = DenoisingAutoencoder(
        n_channels=X_input.shape[1], n_samples=X_input.shape[2],
        latent_dim=config.dae_latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.dae_lr,
                                 weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.dae_epochs, eta_min=config.dae_lr * 0.01)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(config.dae_epochs):
        model.train()
        tr_sum = 0.0
        for bx, bt in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), bt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_sum += loss.item() * bx.shape[0]
        scheduler.step()
        tr_loss = tr_sum / len(tr_idx)
        if va_loader is not None:
            model.eval()
            va_sum = 0.0
            with torch.no_grad():
                for bx, bt in va_loader:
                    va_sum += criterion(model(bx), bt).item() * bx.shape[0]
            va_loss = va_sum / len(va_idx)
        else:
            va_loss = tr_loss
        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        if va_loss < best_val:
            best_val, best_epoch = va_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    _write_loss_csv(os.path.join(run_dir, "dae_losses.csv"),
                    train_losses, val_losses)
    torch.save({
        "state_dict": best_state,
        "epoch": best_epoch,
        "val_loss": best_val,
        "model_config": model_config(model),
    }, os.path.join(run_dir, "dae_best_checkpoint.pt"))
    finetune_summary = finetune_dae_classifier(
        model, X_input[tr_idx], X_target[tr_idx], None, config,
        run_dir=run_dir, seed=seed) if config.dae_finetune_epochs > 0 else None
    summary = {
        "optimizer": "Adam(lr=1e-3, weight_decay=1e-5)",
        "scheduler": "CosineAnnealingLR(T_max=epochs, eta_min=lr*0.01)",
        "loss": "MSELoss",
        "gradient_clip_norm": 1.0,
        "batch_size": config.dae_batch_size,
        "epochs": config.dae_epochs,
        "n_train_trials": len(tr_idx),
        "n_val_trials": len(va_idx),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val),
        "final_train_loss": float(train_losses[-1]),
        "final_val_loss": float(val_losses[-1]),
        "finetune": finetune_summary,
        "model": model_config(model),
    }
    save_json(os.path.join(run_dir, "dae_training_summary.json"), summary)
    return model, train_losses, val_losses, summary


def finetune_dae_classifier(model, X_input, X_target, y_labels, config,
                            run_dir=None, seed=42):
    """Task-aware finetuning with validation split and best-checkpoint restore."""
    if y_labels is None:
        return None
    torch.manual_seed(seed + 1)
    device = torch.device("cpu")
    n_total = len(X_input)
    n_val = max(1, int(n_total * config.dae_val_split))
    n_val = min(n_val, n_total - 1) if n_total > 1 else 0
    idx = np.random.RandomState(seed + 1).permutation(n_total)
    tr_idx, va_idx = (idx[n_val:], idx[:n_val]) if n_val else (idx, np.array([], int))

    inp_norm, means, stds = normalize_trials(X_input)
    tgt_norm = (X_target - means) / stds
    y = np.asarray(y_labels, dtype=int)
    n_classes = len(np.unique(y))
    head = ClassificationHead(config.dae_latent_dim, n_classes).to(device)
    model = model.to(device)

    def _loader(indices, shuffle):
        return DataLoader(TensorDataset(
            torch.FloatTensor(inp_norm[indices]),
            torch.FloatTensor(tgt_norm[indices]),
            torch.LongTensor(y[indices])),
            batch_size=config.dae_batch_size, shuffle=shuffle)

    tr_loader = _loader(tr_idx, True)
    va_loader = _loader(va_idx, False) if n_val else None
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(head.parameters()),
        lr=config.dae_finetune_lr, weight_decay=1e-5)
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
    lam = config.dae_lambda_rec
    epochs = config.dae_finetune_epochs

    losses, val_losses = [], []
    best_val, best_epoch, best_state = float("inf"), 0, None
    for ep in range(epochs):
        model.train()
        head.train()
        tot = 0.0
        for bx, bt, by in tr_loader:
            optimizer.zero_grad()
            loss = lam * mse(model(bx), bt) + (1 - lam) * ce(head(model.encode(bx)), by)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(head.parameters()), max_norm=1.0)
            optimizer.step()
            tot += loss.item() * bx.shape[0]
        tr_loss = tot / len(tr_idx)
        if va_loader is not None:
            model.eval()
            head.eval()
            vtot = 0.0
            with torch.no_grad():
                for bx, bt, by in va_loader:
                    vtot += (lam * mse(model(bx), bt)
                             + (1 - lam) * ce(head(model.encode(bx)), by)).item() * bx.shape[0]
            va_loss = vtot / len(va_idx)
        else:
            va_loss = tr_loss
        losses.append(tr_loss)
        val_losses.append(va_loss)
        if va_loss < best_val:
            best_val, best_epoch = va_loss, ep + 1
            best_state = {
                "dae": copy.deepcopy(model.state_dict()),
                "head": copy.deepcopy(head.state_dict()),
            }
    if best_state is not None:
        model.load_state_dict(best_state["dae"])
        head.load_state_dict(best_state["head"])
    model.eval()
    if run_dir:
        _write_loss_csv(os.path.join(run_dir, "dae_finetune_losses.csv"),
                        losses, val_losses)
    return {
        "epochs": epochs,
        "lambda_rec": lam,
        "lr": config.dae_finetune_lr,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val),
        "n_train_trials": len(tr_idx),
        "n_val_trials": len(va_idx),
    }


def denoise_batch(model, X, batch_size=256):
    """Run a trained DAE on (n_trials, n_channels, n_samples) data.

    Inference is performed in bounded chunks. Because the model is in eval
    mode, Conv1d and BatchNorm1d operate independently per trial, so the
    chunked output is numerically identical to passing all trials at once
    while avoiding multi-gigabyte activations on large datasets.
    """
    device = torch.device("cpu")
    norm, means, stds = normalize_trials(X)
    out = np.empty_like(norm)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(norm), batch_size):
            stop = min(start + batch_size, len(norm))
            chunk = torch.FloatTensor(norm[start:stop]).to(device)
            out[start:stop] = model(chunk).cpu().numpy()
    if was_training:
        model.train()
    return denormalize_trials(out, means, stds)
