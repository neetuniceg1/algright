"""Shared network used by all conditions (paper section 4.6).

F  : feature extractor  -> z
C  : class classifier   -> motor imagery logits
D  : domain discriminator -> source/target logits (DANN only, preceded by GRL)

Source-only / CORAL / MMD use F + C and differ only in their training loss.
DANN additionally uses D with a gradient reversal layer.
"""

import torch
import torch.nn as nn

from .config import UDAConfig
from .losses import GradientReversalLayer


class UDANet(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, cfg: UDAConfig,
                 use_domain: bool = False):
        super().__init__()
        self.use_domain = bool(use_domain)

        layers = []
        dim = int(input_dim)
        for hidden in cfg.hidden_dims:
            layers.extend([
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
            ])
            dim = hidden
        layers.extend([
            nn.Linear(dim, cfg.feature_dim),
            nn.ReLU(),
        ])
        self.feature = nn.Sequential(*layers)
        self.classifier = nn.Linear(cfg.feature_dim, int(n_classes))

        self.grl = GradientReversalLayer(alpha=1.0)
        self.domain_head = None
        if self.use_domain:
            self.domain_head = nn.Sequential(
                self.grl,
                nn.Linear(cfg.feature_dim, cfg.feature_dim),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.feature_dim, 2),
            )

    def extract(self, x):
        """Return learned representation z (used for alignment metrics)."""
        return self.feature(x)

    def forward(self, x, return_domain: bool = False):
        z = self.feature(x)
        logits = self.classifier(z)
        domain_logits = None
        if return_domain:
            if self.domain_head is None:
                raise RuntimeError("Domain head only exists for the DANN model.")
            domain_logits = self.domain_head(z)
        return logits, z, domain_logits


class RawConvFeatureExtractor(nn.Module):
    """Braindecode backbone adapted for UDA (returns feature vector z)."""

    def __init__(self, n_chans: int, n_times: int, feature_dim: int, dropout: float = 0.25,
                 backbone: str = "shallow_fbcsp"):
        super().__init__()
        from braindecode import models as bd_models

        name = backbone.lower()
        if name in ("shallow_fbcsp", "shallowconvnet", "shallow"):
            self.net = bd_models.ShallowFBCSPNet(
                n_chans=n_chans,
                n_outputs=feature_dim,
                n_times=n_times,
                final_conv_length="auto",
            )
        elif name in ("deep4", "deep4net", "deepconvnet", "deep"):
            self.net = bd_models.Deep4Net(
                n_chans=n_chans,
                n_outputs=feature_dim,
                n_times=n_times,
                final_conv_length="auto",
            )
        else:
            # Try EEGNet variants by name for compatibility across braindecode versions.
            cls = None
            for cand in ("EEGNetv4", "EEGNetv1", "EEGNet"):
                cls = getattr(bd_models, cand, None)
                if cls is not None:
                    break
            if cls is None:
                raise ImportError(f"No supported braindecode backbone found for '{backbone}'")
            self.net = cls(
                n_chans=n_chans,
                n_outputs=feature_dim,
                n_times=n_times,
                final_conv_length="auto",
            )

    def forward(self, x):
        # x: (B, C, T)
        return self.net(x)


class RawUDANet(nn.Module):
    """UDA wrapper around a raw-EEG conv feature extractor."""

    def __init__(self, n_chans: int, n_times: int, n_classes: int, cfg: UDAConfig,
                 use_domain: bool = False):
        super().__init__()
        self.use_domain = bool(use_domain)
        self.feature = RawConvFeatureExtractor(
            n_chans=n_chans,
            n_times=n_times,
            feature_dim=cfg.feature_dim,
            dropout=cfg.dropout,
            backbone=getattr(cfg, "backbone", "shallow_fbcsp"),
        )
        self.classifier = nn.Linear(cfg.feature_dim, int(n_classes))
        self.grl = GradientReversalLayer(alpha=1.0)
        self.domain_head = None
        if self.use_domain:
            self.domain_head = nn.Sequential(
                self.grl,
                nn.Linear(cfg.feature_dim, cfg.feature_dim),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.feature_dim, 2),
            )

    def extract(self, x):
        return self.feature(x)

    def forward(self, x, return_domain: bool = False):
        z = self.feature(x)
        logits = self.classifier(z)
        domain_logits = None
        if return_domain:
            if self.domain_head is None:
                raise RuntimeError("Domain head only exists for the DANN model.")
            domain_logits = self.domain_head(z)
        return logits, z, domain_logits


def build_model(input_dim: int, n_classes: int, cfg: UDAConfig,
                method: str, n_chans: int | None = None, n_times: int | None = None):
    """Factory: one architecture per method, identical F/C capacity."""
    use_domain = (method == "dann")
    if getattr(cfg, "backbone", "mlp") != "mlp":
        if n_chans is None or n_times is None:
            raise ValueError("Raw backbone requires n_chans and n_times")
        return RawUDANet(
            n_chans=n_chans,
            n_times=n_times,
            n_classes=n_classes,
            cfg=cfg,
            use_domain=use_domain,
        )
    return UDANet(
        input_dim=input_dim,
        n_classes=n_classes,
        cfg=cfg,
        use_domain=use_domain,
    )
