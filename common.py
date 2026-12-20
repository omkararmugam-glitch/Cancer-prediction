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


PREP = {None: [], "equalize": [Equalize()]}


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
    m = timm.create_model(arch, pretrained=False, num_classes=1000)
    if pretrained_path:
        m.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
    m.reset_classifier(num_classes)
    return m
