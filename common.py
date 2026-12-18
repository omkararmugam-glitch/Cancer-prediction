"""Shared model + preprocessing code used by training and the Streamlit app."""
import timm, torch
from torchvision import transforms as T
from config import IMG_SIZE

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ARCH = "efficientnet_b0"

eval_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_tf(key):
    flips = [T.RandomHorizontalFlip()]
    if key in ("skin", "lung_histo", "colon_histo"):  # no canonical orientation
        flips += [T.RandomVerticalFlip(), T.RandomRotation(90)]
    else:
        flips += [T.RandomRotation(12)]
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        *flips,
        T.ColorJitter(0.2, 0.2, 0.15 if key in ("skin", "oral", "lung_histo", "colon_histo") else 0.0, 0.03 if key.endswith("histo") else 0.0),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def build_model(num_classes, pretrained_path=None):
    m = timm.create_model(ARCH, pretrained=False, num_classes=1000)
    if pretrained_path:
        m.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
    m.reset_classifier(num_classes)
    return m
