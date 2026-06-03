"""
Grad-CAM heatmap generation for retinopathy explainability.
Shows doctors EXACTLY which part of the retina triggered the prediction.
This is the KEY differentiator — explainable AI for medical use!
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from loguru import logger


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Highlights regions that most influenced the model's prediction.
    """

    def __init__(self, model, target_layer):
        self.model       = model
        self.target_layer = target_layer
        self.gradients   = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """Generate Grad-CAM heatmap for input image."""
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward()

        # Weight gradients by global average pooling
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = F.relu(cam)
        cam     = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original retinal image.
    Red = high activation (disease detected here)
    Blue = low activation
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    if original_image.max() <= 1.0:
        original_image = (original_image * 255).astype(np.uint8)

    if original_image.shape[:2] != heatmap_color.shape[:2]:
        heatmap_color = cv2.resize(heatmap_color, (original_image.shape[1], original_image.shape[0]))

    overlaid = cv2.addWeighted(original_image, 1 - alpha, heatmap_color, alpha, 0)
    return overlaid


def generate_explanation(
    model,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Full explanation pipeline:
    1. Get prediction + probabilities
    2. Generate Grad-CAM heatmap
    3. Overlay on original image
    4. Return all results
    """
    from dataset import CLASS_NAMES, CLASS_COLORS

    model.eval()
    image_tensor = image_tensor.to(device)

    # Get prediction
    with torch.no_grad():
        output = model(image_tensor)
        probs  = torch.softmax(output, dim=1)[0].cpu().numpy()

    pred_class = int(probs.argmax())
    confidence = float(probs.max())

    # Generate Grad-CAM
    try:
        # Get last conv layer of EfficientNet-B4
        target_layer = model.backbone.blocks[-1]
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam.generate(image_tensor.requires_grad_(True), pred_class)
        overlay = overlay_heatmap(original_image, heatmap)
        gradcam_available = True
    except Exception as e:
        logger.warning(f"Grad-CAM failed: {e}")
        overlay = original_image
        heatmap = np.zeros((380, 380))
        gradcam_available = False

    return {
        "predicted_class":    pred_class,
        "predicted_label":    CLASS_NAMES[pred_class],
        "confidence":         round(confidence * 100, 2),
        "probabilities":      {CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in range(5)},
        "severity_color":     CLASS_COLORS[pred_class],
        "gradcam_overlay":    overlay,
        "heatmap":            heatmap,
        "gradcam_available":  gradcam_available,
        "requires_referral":  pred_class >= 2,
        "urgency":            "URGENT" if pred_class >= 3 else "REFER" if pred_class >= 2 else "MONITOR" if pred_class == 1 else "NORMAL",
    }
