

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np



WBC_CLASSES = [
    "Neutrophil",       # 0 - Healthy
    "Lymphocyte",       # 1 - Healthy
    "Monocyte",         # 2 - Healthy
    "Eosinophil",       # 3 - Healthy
    "Basophil",         # 4 - Healthy
    "Blast_Malignant",  # 5 - CRITICAL
]

HEALTHY_CLASSES = set(range(5))
BLAST_CLASS = 5

CLASS_RISK = {0: "LOW", 1: "LOW", 2: "LOW", 3: "LOW", 4: "LOW", 5: "CRITICAL"}

NUM_CLASSES = len(WBC_CLASSES)


# ─────────────────────────────────────────────
#  Penalty Matrix (6x6)
# ─────────────────────────────────────────────

def build_penalty_matrix():
    """
    Custom clinical risk penalty matrix:
    - Healthy ↔ Healthy misclassification: 1x
    - Any Healthy → predicted as Blast: 10x (false positive)
    - Blast → predicted as any Healthy: 100x (CRITICAL false negative)
    """
    P = torch.ones(NUM_CLASSES, NUM_CLASSES)
    for i in range(NUM_CLASSES):
        P[i][i] = 0.0
    for j in HEALTHY_CLASSES:
        P[BLAST_CLASS][j] = 100.0   # Blast missed = catastrophic
    for i in HEALTHY_CLASSES:
        P[i][BLAST_CLASS] = 10.0    # Healthy called Blast = concerning
    return P


PENALTY_MATRIX = build_penalty_matrix()


# ─────────────────────────────────────────────
#  Cost-Sensitive Focal Loss
# ─────────────────────────────────────────────

class CostSensitiveFocalLoss(nn.Module):
  

    def __init__(self, penalty_matrix: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.penalty_matrix = penalty_matrix
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        batch_size = logits.size(0)
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)

        # Per-sample cross-entropy
        ce_loss = -log_probs[torch.arange(batch_size), targets]

        # Focal modulation
        p_t = probs[torch.arange(batch_size), targets]
        focal_weight = (1 - p_t) ** self.gamma

        # Cost-sensitive weight
        penalty_matrix = self.penalty_matrix.to(logits.device)
        cost_weights = (probs * penalty_matrix[targets]).sum(dim=1) + 1.0

        loss = self.alpha * focal_weight * cost_weights * ce_loss
        return loss.mean()


# ─────────────────────────────────────────────
#  HemaVision ResNet-50 Model
# ─────────────────────────────────────────────

class HemaVisionModel(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.gap = nn.AdaptiveAvgPool2d(1)

        in_features = backbone.fc.in_features  # 2048
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

        self.feature_maps = None
        self.gradients = None

    def _hook_forward(self, module, input, output):
        self.feature_maps = output

    def _hook_backward(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def register_gradcam_hooks(self):
        last_conv = list(self.features.children())[-1]
        last_conv.register_forward_hook(self._hook_forward)
        last_conv.register_full_backward_hook(self._hook_backward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        pooled = self.gap(features).flatten(1)
        return self.classifier(pooled)

    def get_gradcam(self, logits: torch.Tensor, target_class: int = None) -> np.ndarray:
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        self.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0][target_class] = 1.0
        logits.backward(gradient=one_hot, retain_graph=True)

        gradients = self.gradients[0]
        feature_maps = self.feature_maps[0]
        weights = gradients.mean(dim=(1, 2))
        cam = (weights[:, None, None] * feature_maps).sum(dim=0)
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# ─────────────────────────────────────────────
#  EfficientNet-B3 Alternative
# ─────────────────────────────────────────────

class HemaVisionEfficientNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        weights = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_features = backbone.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x.flatten(1))


# ─────────────────────────────────────────────
#  Risk Assessment
# ─────────────────────────────────────────────

def assess_risk(class_idx: int, confidence: float) -> dict:
    is_blast = (class_idx == BLAST_CLASS)
    risk_level = "CRITICAL" if is_blast else "LOW"

    if is_blast:
        if confidence >= 0.85:
            advisory = "⚠️ HIGH CONFIDENCE BLAST DETECTED. Immediate hematologist review required."
            urgency = "IMMEDIATE"
        elif confidence >= 0.60:
            advisory = "⚠️ PROBABLE BLAST CELL. Urgent clinical correlation recommended."
            urgency = "URGENT"
        else:
            advisory = "⚠️ POSSIBLE BLAST (LOW CONFIDENCE). Repeat smear and clinical review advised."
            urgency = "MODERATE"
    else:
        advisory = f"✅ Normal {WBC_CLASSES[class_idx]} identified. No immediate clinical concern."
        urgency = "NONE"

    return {
        "risk_level": risk_level,
        "urgency": urgency,
        "advisory": advisory,
        "class_name": WBC_CLASSES[class_idx],
        "class_idx": class_idx,
        "confidence": round(confidence * 100, 2),
    }
