"""Registry of the cancer-detection modules: data location, classes and display info."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# ONCO_DATA can point at a pre-resized copy of the data to speed up CPU training
DATA = Path(os.environ.get("ONCO_DATA") or Path(__file__).resolve().parent.parent / "data")
MODELS = ROOT / "models"
SPLITS = ROOT / "splits"
IMG_SIZE = 224

MODULES = {
    "brain": {
        "title": "Brain tumor (MRI)",
        "icon": "🧠",
        "modality": "Brain MRI slice",
        "dirs": {
            "Glioma": ["brain_raw/Training/glioma_tumor", "brain_raw/Testing/glioma_tumor"],
            "Meningioma": ["brain_raw/Training/meningioma_tumor", "brain_raw/Testing/meningioma_tumor"],
            "No tumor": ["brain_raw/Training/no_tumor", "brain_raw/Testing/no_tumor"],
            "Pituitary": ["brain_raw/Training/pituitary_tumor", "brain_raw/Testing/pituitary_tumor"],
        },
        "positive": ["Glioma", "Meningioma", "Pituitary"],
        "source": "https://github.com/sartajbhuvaji/brain-tumor-classification-dataset",
        "about": "Classifies a T1-weighted contrast MRI slice as glioma, meningioma, pituitary tumor or no tumor.",
    },
    "skin": {
        "title": "Skin cancer (dermoscopy)",
        "icon": "🩹",
        "modality": "Dermoscopic / close-up skin lesion photo",
        "dirs": {
            "Benign": ["skin_raw/Project Code/data/train/benign", "skin_raw/Project Code/data/test/benign"],
            "Malignant": ["skin_raw/Project Code/data/train/malignant", "skin_raw/Project Code/data/test/malignant"],
        },
        "positive": ["Malignant"],
        "source": "ISIC archive subset (Kaggle 'Skin Cancer: Malignant vs. Benign'), via https://github.com/yashmudgal05/Skin-Lesion-Analysis-Towards-Melanoma-Detection-Using-ML-and-DL",
        "about": "Classifies a skin lesion image as benign or malignant (melanoma and other malignant lesions).",
    },
    "breast": {
        "title": "Breast cancer (ultrasound)",
        "icon": "🎗️",
        "modality": "Breast ultrasound image",
        "dirs": {
            "Benign": ["breast_raw/data/clean/benign"],
            "Malignant": ["breast_raw/data/clean/malignant"],
            "Normal": ["breast_raw/data/clean/normal"],
        },
        "positive": ["Malignant"],
        "source": "BUSI – Breast Ultrasound Images Dataset (Al-Dhabyani et al., 2020), via https://github.com/ristonestorovic1989/busi-breast-cancer-ai",
        "about": "Classifies a breast ultrasound image as normal, benign mass or malignant mass.",
    },
    "lung": {
        "title": "Lung cancer (CT)",
        "icon": "🫁",
        "modality": "Chest CT slice",
        "dirs": {
            "Benign": ["lung_raw/Bengin cases"],
            "Malignant": ["lung_raw/Malignant cases"],
            "Normal": ["lung_raw/Normal cases"],
        },
        "positive": ["Malignant"],
        "source": "IQ-OTH/NCCD lung cancer dataset, via https://github.com/hamdalla93/The-IQ-OTHNCCD-lung-cancer-dataset",
        "about": "Classifies a chest CT slice as normal, benign nodule or malignant nodule.",
    },
    "kidney": {
        "title": "Kidney tumor (CT)",
        "icon": "🫘",
        "modality": "Abdominal CT slice",
        "dirs": {
            "Cyst": ["kidney_raw/px/processed_images/Cyst"],
            "Normal": ["kidney_raw/px/processed_images/Normal"],
            "Stone": ["kidney_raw/px/processed_images/Stone"],
            "Tumor": ["kidney_raw/px/processed_images/Tumor"],
        },
        "positive": ["Tumor"],
        "source": "CT KIDNEY DATASET: Normal-Cyst-Tumor-Stone (Islam et al., 2022), 1,000 random images per class, via https://github.com/aaronzeinali/kidneyCT",
        "about": "Classifies an abdominal CT slice as kidney tumor, cyst, stone or normal.",
    },
    "lung_histo": {
        "title": "Lung cancer (histopathology)",
        "icon": "🔬",
        "modality": "H&E-stained lung tissue slide patch",
        "dirs": {
            "Adenocarcinoma": ["lc25000_raw/lung_colon_image_set/lung_image_sets/lung_aca"],
            "Benign tissue": ["lc25000_raw/lung_colon_image_set/lung_image_sets/lung_n"],
            "Squamous cell carcinoma": ["lc25000_raw/lung_colon_image_set/lung_image_sets/lung_scc"],
        },
        "positive": ["Adenocarcinoma", "Squamous cell carcinoma"],
        "source": "LC25000 (Borkowski et al., 2019), 1,000 random images per class, via https://github.com/akrlowicz/lung-cancer-tissue-classification",
        "about": "Classifies a lung tissue histopathology image as adenocarcinoma, squamous cell carcinoma or benign.",
    },
    "colon_histo": {
        "title": "Colon cancer (histopathology)",
        "icon": "🧫",
        "modality": "H&E-stained colon tissue slide patch",
        "dirs": {
            "Adenocarcinoma": ["lc25000_raw/lung_colon_image_set/colon_image_sets/colon_aca"],
            "Benign tissue": ["lc25000_raw/lung_colon_image_set/colon_image_sets/colon_n"],
        },
        "positive": ["Adenocarcinoma"],
        "source": "LC25000 (Borkowski et al., 2019), 1,000 random images per class, via https://github.com/akrlowicz/lung-cancer-tissue-classification",
        "about": "Classifies a colon tissue histopathology image as adenocarcinoma or benign.",
    },
    "oral": {
        "title": "Oral cancer (mouth photo)",
        "icon": "👄",
        "modality": "Clinical photo of the oral cavity",
        "dirs": {
            "Normal": ["oral_raw/Content_3class_new/normal"],
            "Oral cancer": ["oral_raw/Content_3class_new/oral_cancer"],
            "Pre-cancer": ["oral_raw/Content_3class_new/pre_cancer"],
        },
        "positive": ["Oral cancer", "Pre-cancer"],
        "source": "Hospital oral-cavity photo set (original, non-augmented images) via https://github.com/Shaz-5/oral-cancer-classification",
        "about": "Classifies a mouth photo as normal, pre-cancerous lesion or oral cancer. Pre-cancer counts towards the alert.",
    },
}
