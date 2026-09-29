import torch.nn as nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


def build_r2plus1d_18(num_classes, pretrained=True):
    """R(2+1)D-18 with Kinetics-400 weights and a fresh `num_classes`-way final layer."""
    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
