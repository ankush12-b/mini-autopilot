"""Model and device helpers."""
import torch
import segmentation_models_pytorch as smp

from src.palette import NUM_CLASSES


def get_device(verbose=True):
    """Use Apple's MPS GPU if available, otherwise fall back to CPU."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if verbose:
        print(f"Using device: {device}")
    return device


def build_model(pretrained=True):
    """U-Net with a ResNet-34 encoder, 5 output classes."""
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=NUM_CLASSES,
    )
