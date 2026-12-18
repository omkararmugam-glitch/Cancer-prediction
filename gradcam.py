"""Grad-CAM for timm EfficientNet: heatmap of which pixels drove a class score."""
import numpy as np, torch, cv2


def gradcam(model, x, class_idx):
    model.eval()
    feats = model.forward_features(x)          # (1, C, h, w) last conv block
    feats.retain_grad()
    logits = model.forward_head(feats)
    model.zero_grad(); logits[0, class_idx].backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))[0].detach().numpy()
    return cam / (cam.max() + 1e-8)


def overlay(img_rgb, cam, alpha=0.45):
    h, w = img_rgb.shape[:2]
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * img_rgb + alpha * heat)
