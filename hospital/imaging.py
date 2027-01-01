"""Uploaded files -> upright RGB pictures, and the plain forward pass. No Streamlit here, so tests can import it."""
import io

import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1600  # larger images are shrunk: the model sees 224 px anyway and display stays fast


def to_rgb(img):
    """Any PIL image (phone photo, 16-bit, palette, CMYK, transparent) -> upright 8-bit RGB."""
    img = ImageOps.exif_transpose(img)  # phone photos are often stored sideways
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):  # 16/32-bit scans: rescale instead of clipping
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, (0.5, 99.5))
        img = Image.fromarray((np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))  # transparent areas become black, like a scan background
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def is_dicom(name, data):
    return name.lower().endswith(".dcm") or data[128:132] == b"DICM"


def read_dicom(data):
    """DICOM scan -> RGB image: middle frame of multi-frame files, VOI/window applied, MONOCHROME1 inverted."""
    import pydicom
    from pydicom.pixels import apply_voi_lut

    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array
    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    if frames > 1:
        arr = arr[frames // 2]
    if getattr(ds, "SamplesPerPixel", 1) == 1:
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass
    arr = arr.astype(np.float32)
    arr = (arr - arr.min()) / max(1e-6, float(arr.max() - arr.min())) * 255
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = 255 - arr  # MONOCHROME1 stores bright as low values
    return to_rgb(Image.fromarray(arr.astype(np.uint8)))


def name_in_file(name, data):
    """The patient's name written inside a DICOM file ("" when there is none), to catch a scan filed under the wrong person."""
    if not is_dicom(name, data):
        return ""
    import pydicom
    try:
        ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
        return " ".join(str(getattr(ds, "PatientName", "") or "").replace("^", " ").split())
    except Exception:
        return ""


def same_name(a, b):
    """True when two names share at least one word of three letters or more (order and initials differ between systems)."""
    words = [{w for w in "".join(c.lower() if c.isalpha() else " " for c in n).split() if len(w) > 2} for n in (a, b)]
    return bool(words[0] & words[1]) or not all(words)


def read_upload(f):
    """Open an uploaded image or DICOM file; raises ValueError with a readable message."""
    data = f.getvalue()
    if not data:
        raise ValueError("the file is empty")
    if is_dicom(f.name, data):
        try:
            return read_dicom(data)
        except Exception as e:
            raise ValueError(f"not a readable DICOM image ({e})") from e
    try:
        return to_rgb(Image.open(io.BytesIO(data)))
    except Exception as e:
        raise ValueError("not a supported image, or the file is damaged") from e


def predict(members, img, tta):
    """(n_members, n_classes) probabilities; the app averages and calibrates them with trust.decide."""
    import torch
    probs = []
    with torch.no_grad():
        for model, tf in members:
            x = tf(img).unsqueeze(0)
            p = model(x).softmax(1)
            if tta:  # average with a horizontally flipped copy
                p = (p + model(torch.flip(x, dims=[3])).softmax(1)) / 2
            probs.append(p[0])
    return torch.stack(probs).numpy()
