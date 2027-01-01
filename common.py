"""Shared model + preprocessing code used by training and the Streamlit app."""
import timm, torch
from torchvision import transforms as T
from config import IMG_SIZE

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ARCH = "efficientnet_b0"

class Equalize:
    """Grey-level histogram equalisation. Used for lung CT, where the classes came from collections with
    different brightness and windowing: equalising makes the model blind to those global intensity cues."""

    def __call__(self, im):
        from PIL import ImageOps
        return ImageOps.equalize(im.convert("L")).convert("RGB")


class BodyCrop:
    """CT slices from different hospitals differ in margin, table and brightness. Crop to the body, pad to a square and
    stretch the grey levels inside the body, so that the model sees the same framing everywhere."""

    def __call__(self, im, mask=None):
        """mask: an optional label map that gets the same crop and padding (used to train the tumour finder)."""
        import numpy as np
        from PIL import Image
        from scipy import ndimage
        g = np.asarray(im.convert("L")).astype(np.float32); h, w = g.shape
        edge = np.concatenate([g[:4].ravel(), g[-4:].ravel(), g[:, :4].ravel(), g[:, -4:].ravel()])
        r = max(1, min(h, w) // 100)
        smooth = ndimage.uniform_filter(g, 2 * r + 1)
        body = ndimage.binary_opening(smooth > min(float(np.median(edge)), 60.0) + 7, iterations=2 * r)  # drops table and text
        lab, n = ndimage.label(body)
        if n:
            size = np.bincount(lab.ravel()); size[0] = 0; big = lab == size.argmax()
            if size.max() > 0.08 * h * w:
                ys, xs = np.where(big); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                inner = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(big, 4 * r), iterations=4 * r)[4 * r:-4 * r, 4 * r:-4 * r])
                g = np.where(inner, g, 0)[y0:y1, x0:x1]; inner = inner[y0:y1, x0:x1]
                lo, hi = np.percentile(g[inner], [2, 97]); hi = max(hi, lo + 10)
                g = np.clip((g - lo) / (hi - lo), 0, 1) * 255
                mask = None if mask is None else mask[y0:y1, x0:x1]
        side = max(g.shape); out = np.zeros((side, side), np.uint8); t, l = (side - g.shape[0]) // 2, (side - g.shape[1]) // 2
        out[t:t + g.shape[0], l:l + g.shape[1]] = g
        out = Image.fromarray(out).convert("RGB")
        if mask is None:
            return out
        m = np.zeros((side, side), np.uint8); m[t:t + g.shape[0], l:l + g.shape[1]] = mask
        return out, m


PREP = {None: [], "equalize": [Equalize()], "body": [BodyCrop()]}


def make_eval_tf(size=IMG_SIZE, prep=None):
    return T.Compose([*PREP[prep], T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


eval_tf = make_eval_tf()


def train_tf(key, size=IMG_SIZE, prep=None, strong=False):
    if strong:  # domain-generalisation augmentation: other scanners, cameras, stains and zoom levels
        flips = [T.RandomHorizontalFlip()]
        flips += [T.RandomVerticalFlip(), T.RandomRotation(90)] if key in ("skin", "lung_histo", "colon_histo") else [T.RandomRotation(15)]
        return T.Compose([
            *PREP[prep],
            T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(0.8, 1.25)), *flips,
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.35 if key != "breast" else 0.0, 0.06 if key != "breast" else 0.0)], p=0.8),
            T.RandomGrayscale(0.1 if key != "breast" else 0.0),
            T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3), T.RandomAdjustSharpness(2, p=0.3),
            T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    flips = [T.RandomHorizontalFlip()]
    if key in ("skin", "lung_histo", "colon_histo"):  # no canonical orientation
        flips += [T.RandomVerticalFlip(), T.RandomRotation(90)]
    else:
        flips += [T.RandomRotation(12)]
    return T.Compose([
        *PREP[prep],
        T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        *flips,
        T.ColorJitter(0.2, 0.2, 0.15 if key in ("skin", "oral", "lung_histo", "colon_histo") else 0.0, 0.03 if key.endswith("histo") else 0.0),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def build_model(num_classes, pretrained_path=None, arch=ARCH):
    if (arch or ARCH).startswith("outline"):  # outline1 / outline2: number of maps (lung: tumour; kidney: kidney + tumour)
        from outline import OutlineNet
        return OutlineNet(num_classes, int(arch[len("outline"):]))
    m = timm.create_model(arch, pretrained=False, num_classes=1000)
    if pretrained_path:
        m.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
    m.reset_classifier(num_classes)
    return m
