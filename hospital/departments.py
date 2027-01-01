"""The eight tests of the hospital: department, short name and icon. Order = order on screen."""
from config import MODELS, MODULES

TESTS = {
    "brain": ("Neurology", "Brain MRI", "neurology"),
    "lung": ("Chest medicine", "Lung CT", "pulmonology"),
    "kidney": ("Urology", "Kidney CT", "nephrology"),
    "breast": ("Breast clinic", "Breast ultrasound", "radiology"),
    "skin": ("Dermatology", "Skin photo", "dermatology"),
    "oral": ("Oral medicine", "Mouth photo", "dentistry"),
    "lung_histo": ("Pathology", "Lung tissue slide", "biotech"),
    "colon_histo": ("Pathology", "Colon tissue slide", "gastroenterology"),
}
DEPARTMENTS = list(dict.fromkeys(d for d, _, _ in TESTS.values())) + ["Oncology", "General medicine"]


def available():
    return [k for k in TESTS if k in MODULES and (MODELS / f"{k}.pt").exists() and (MODELS / f"{k}.json").exists()]


def department(key):
    return TESTS[key][0]


def test_name(key):
    return TESTS[key][1]


def icon(key):
    return f":material/{TESTS[key][2]}:"


def label(key):
    return f"{icon(key)} {TESTS[key][1]}"


def kind(key):
    """Name of the image type inside a sentence, e.g. "chest CT slice"."""
    return " ".join(w if w.isupper() else w.lower() for w in MODULES[key]["modality"].split())
