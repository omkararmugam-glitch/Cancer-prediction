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
            # second hospital: Bahawal Victoria Hospital, Pakistan (T2-weighted; zenodo 7047164, CC BY 4.0)
            "Glioma": ["brain_raw/Training/glioma_tumor", "brain_raw/Testing/glioma_tumor", "bvh_raw/glioma"],
            "Meningioma": ["brain_raw/Training/meningioma_tumor", "brain_raw/Testing/meningioma_tumor", "bvh_raw/meningioma"],
            "No tumor": ["brain_raw/Training/no_tumor", "brain_raw/Testing/no_tumor"],
            "Pituitary": ["brain_raw/Training/pituitary_tumor", "brain_raw/Testing/pituitary_tumor", "bvh_raw/pituitary"],
        },
        "positive": ["Glioma", "Meningioma", "Pituitary"],
        "source": "https://github.com/sartajbhuvaji/brain-tumor-classification-dataset, plus Bahawal Victoria Hospital T2 MRI (Pakistan, CC BY 4.0), via https://zenodo.org/records/7047164",
        "about": "Classifies a brain MRI slice (T1 with contrast or T2) as glioma, meningioma, pituitary tumor or no tumor.",
    },
    "skin": {
        "title": "Skin cancer (dermoscopy)",
        "icon": "🩹",
        "modality": "Dermoscopic or clinical close-up skin lesion photo",
        "dirs": {
            # second source: Fitzpatrick17k clinical photos, all skin tones ("Fitz Selected", zenodo 17470940, CC BY 4.0)
            "Benign": ["skin_raw/Project Code/data/train/benign", "skin_raw/Project Code/data/test/benign", "fitz_raw/nv", "fitz_raw/bkl", "fitz_raw/df", "bcn_raw/benign", "milk_raw/benign", "pad_raw/benign"],
            "Malignant": ["skin_raw/Project Code/data/train/malignant", "skin_raw/Project Code/data/test/malignant", "fitz_raw/mel", "fitz_raw/bcc", "fitz_raw/scc", "bcn_raw/malignant", "milk_raw/malignant", "pad_raw/malignant"],
        },
        "positive": ["Malignant"],
        "source": "ISIC archive subset (Kaggle 'Skin Cancer: Malignant vs. Benign'), via https://github.com/yashmudgal05/Skin-Lesion-Analysis-Towards-Melanoma-Detection-Using-ML-and-DL, plus Fitzpatrick17k clinical photos (Fitz Selected, CC BY 4.0), via https://zenodo.org/records/17470940, plus BCN20000 (Hospital Clínic Barcelona, CC BY-NC 4.0) and MILK10k (ISIC, CC BY-NC 4.0), training only, and PAD-UFES-20 phone photos (Espírito Santo, Brazil, CC BY 4.0), via https://data.mendeley.com/datasets/zr7vgbcyr2/1",
        "about": "Classifies a skin lesion image as benign or malignant (melanoma and other malignant lesions).",
    },
    "breast": {
        "title": "Breast cancer (ultrasound)",
        "icon": "🎗️",
        "modality": "Breast ultrasound image",
        "dirs": {
            # second hospital: BUS-BRA (Brazil, 1,064 patients; benign and malignant only)
            "Benign": ["breast_raw/data/clean/benign", "busbra_raw/benign", "busuclm_raw/benign", "bcmid_raw/benign"],
            "Malignant": ["breast_raw/data/clean/malignant", "busbra_raw/malignant", "busuclm_raw/malignant", "bcmid_raw/malignant"],
            "Normal": ["breast_raw/data/clean/normal", "busuclm_raw/normal", "bcmid_raw/normal"],
        },
        "positive": ["Malignant"],
        "source": "BUSI – Breast Ultrasound Images Dataset (Al-Dhabyani et al., 2020, Egypt), via https://github.com/ristonestorovic1989/busi-breast-cancer-ai, BUS-CoT (ultrasoundcases.info and case-report scans) and US3M (Harbin, China) for the zoomed-in lump networks, "
                  "plus BUS-BRA (Gómez-Flores et al., 2024, Brazil, MIT-style licence in licenses/BUSBRA_LICENSE.txt, cite doi:10.1002/mp.16812), via https://zenodo.org/records/8231412, plus BUS-UCLM (Spain, CC BY 4.0, Vallez et al. 2025), via https://github.com/Knightrider16/ResNet50_BUS-UCLM, plus BCMID ultrasound (Ayady Almostakbal Hospital, Alexandria, Egypt; CC BY 4.0; patient-level pathology labels), via https://zenodo.org/records/19402690",
        "about": "Classifies a breast ultrasound image as normal, benign mass or malignant mass.",
    },
    "lung": {
        "title": "Lung cancer (CT)",
        "icon": "🫁",
        "modality": "Chest CT slice",
        "dirs": {
            "Benign": ["lung_raw/Bengin cases", "lndb_raw/benign"],
            # second hospital/source: "Chest CT-Scan images" (cancer and normal only, no benign class)
            "Malignant": ["lung_raw/Malignant cases"] + [f"chestct_raw/{s}/{c}" for s in ("train", "valid", "test") for c in (
                "adenocarcinoma", "large.cell.carcinoma", "squamous.cell.carcinoma",
                "adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib", "large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa",
                "squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa")] + ["dx_raw/malignant", "nsclc_raw/malignant", "msd_raw/malignant", "lndb_raw/malignant"],
            "Normal": ["lung_raw/Normal cases"] + [f"chestct_raw/{s}/normal" for s in ("train", "valid", "test")] + ["dx_raw/normal", "nsclc_raw/normal", "msd_raw/normal"],
        },
        "positive": ["Malignant"],
        "source": "IQ-OTH/NCCD lung cancer dataset (Iraq), via https://github.com/hamdalla93/The-IQ-OTHNCCD-lung-cancer-dataset, "
                  "plus the 'Chest CT-Scan images' set (a second source; cancer and normal), via "
                  "https://github.com/hallowshaw/Lung-Cancer-Prediction-using-CNN-and-Transfer-Learning, "
                  "plus, for training only, Lung-PET-CT-Dx (China), NSCLC-Radiomics (Netherlands, CC BY-NC 3.0), LNDb (Portugal, CC BY-NC-ND 4.0) "
                  "and the Medical Segmentation Decathlon lung task (USA, CC BY-SA 4.0)",
        "about": "Classifies a chest CT slice as normal, benign nodule or malignant nodule.",
    },
    "kidney": {
        "title": "Kidney tumor (CT)",
        "icon": "🫘",
        "modality": "Abdominal CT slice",
        "dirs": {
            "Cyst": ["kidney_raw/px/processed_images/Cyst", "kits23_raw/Cyst"],
            "Normal": ["kidney_raw/px/processed_images/Normal", "kits_raw/Normal", "kits23_raw/Normal"],
            "Stone": ["kidney_raw/px/processed_images/Stone"],
            "Tumor": ["kidney_raw/px/processed_images/Tumor", "kits_raw/Tumor", "kits23_raw/Tumor"],
        },
        "positive": ["Tumor"],
        "source": "CT KIDNEY DATASET: Normal-Cyst-Tumor-Stone (Islam et al., 2022), 1,000 random images per class, via https://github.com/aaronzeinali/kidneyCT, plus KiTS19 and KiTS23 (US surgical patients with expert tumour outlines, CC BY-NC-SA 4.0), training only",
        "about": "Classifies an abdominal CT slice as kidney tumor, cyst, stone or normal.",
    },
    "lung_histo": {
        "title": "Lung cancer (histopathology)",
        "icon": "🔬",
        "modality": "H&E-stained lung tissue slide patch",
        "dirs": {
            "Adenocarcinoma": ["lc25000_raw/lung_colon_image_set/lung_image_sets/lung_aca", "lunghist_raw/aca", "wsss_raw/aca", "tcga_raw/aca"],
            "Benign tissue": ["lc25000_raw/lung_colon_image_set/lung_image_sets/lung_n", "lunghist_raw/nor", "wsss_raw/nor"],
            "Squamous cell carcinoma": ["lc25000_raw/lung_colon_image_set/lung_image_sets/lung_scc", "lunghist_raw/scc", "tcga_raw/scc"],
        },
        "positive": ["Adenocarcinoma", "Squamous cell carcinoma"],
        "source": "LC25000 (Borkowski et al., 2019), 1,000 random images per class, via https://github.com/akrlowicz/lung-cancer-tissue-classification, plus LungHist700 (Spain) and WSSS4LUAD (Guangdong, China), training only, and TCGA-UT tiles (about 870 patients from US and other hospitals, CC BY-NC-SA 4.0), via https://huggingface.co/datasets/dakomura/tcga-ut",
        "about": "Classifies a lung tissue histopathology image as adenocarcinoma, squamous cell carcinoma or benign.",
    },
    "colon_histo": {
        "title": "Colon cancer (histopathology)",
        "icon": "🧫",
        "modality": "H&E-stained colon tissue slide patch",
        "dirs": {
            # second hospital: IRCCS Istituto Tumori Bari, Italy (zenodo 7109754, CC BY 4.0; 1,000 tumour + 1,000 normal-mucosa tiles)
            "Adenocarcinoma": ["lc25000_raw/lung_colon_image_set/colon_image_sets/colon_aca", "bari_raw/tumor"],
            "Benign tissue": ["lc25000_raw/lung_colon_image_set/colon_image_sets/colon_n", "bari_raw/normal"],
        },
        "positive": ["Adenocarcinoma"],
        "source": "LC25000 (Borkowski et al., 2019), 1,000 random images per class, via https://github.com/akrlowicz/lung-cancer-tissue-classification, plus 1,000 tumour and 1,000 normal-mucosa tiles from IRCCS Istituto Tumori Bari (Italy, CC BY 4.0), via https://zenodo.org/records/7109754",
        "about": "Classifies a colon tissue histopathology image as adenocarcinoma or benign.",
    },
    "oral": {
        "title": "Oral cancer (mouth photo)",
        "icon": "👄",
        "modality": "Clinical photo of the oral cavity",
        "dirs": {
            # second source: oral cancer lips/tongue photos (zenodo 11371663, CC BY 4.0; cancer vs healthy only)
            "Normal": ["oral_raw/Content_3class_new/normal", "oralz_raw/healthy", "oralmd_raw/Normal"],
            "Oral cancer": ["oral_raw/Content_3class_new/oral_cancer", "oralz_raw/cancer", "oralmd_raw/OCA", "photomoci_raw/neoplastic"],
            # third source: oral mucosal disease photos (Yu et al., China); leukoplakia, lichen planus and
            # submucous fibrosis are oral potentially malignant disorders, so they count as pre-cancer
            "Pre-cancer": ["oral_raw/Content_3class_new/pre_cancer", "oralmd_raw/OLK", "oralmd_raw/OLP", "oralmd_raw/OSF",
                           "oraltrid_raw/OLK", "oraltrid_raw/OLP"],
            # harmless sores (aphthous or from a bite/denture): without them the model called 9 in 10 ulcers suspicious
            "Benign ulcer": ["photomoci_raw/aphthous", "photomoci_raw/traumatic", "oraltrid_raw/OBU"],
        },
        "positive": ["Oral cancer", "Pre-cancer"],
        "source": "Hospital oral-cavity photo set (original, non-augmented images) via https://github.com/Shaz-5/oral-cancer-classification, plus lips/tongue photos (CC BY 4.0), via https://zenodo.org/records/11371663, plus oral mucosal disease photos (Yu et al.) via https://huggingface.co/datasets/HRruiH/Dataset-of-oral-mucosal-diseases, plus PhotoMOCI (Universities of Pisa and Palermo, Italy; CC BY-ND 4.0), doi:10.34740/KAGGLE/DS/6080111, plus OralTriD (CC BY 4.0), via https://zenodo.org/records/15702341",
        "about": "Classifies a mouth photo as normal, benign ulcer, pre-cancerous lesion or oral cancer. Cancer and pre-cancer count towards the alert.",
    },
}

# Training-only sources: their images are never copied into the app (demo images, similar-case thumbnails), because the
# licence is unstated or forbids changed copies, or hospital numbers are printed on the scan.
NO_REDISTRIBUTE = ("photomoci_raw", "uscases_raw", "buscotweb_raw", "tuhd_raw", "us3m_raw", "buet_raw", "kits_raw", "bcn_raw", "milk_raw", "lunghist_raw", "wsss_raw", "tcga_raw", "dx_raw", "nsclc_raw", "lndb_raw", "msd_raw", "kits23_raw")
