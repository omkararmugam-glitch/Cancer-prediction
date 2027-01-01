# OncoVision: hospital system with AI cancer detection (Streamlit + PyTorch)

Register patients, let eight computer-vision models read their scans, and have a doctor check and sign every result.
**Research demo, not a medical device:** real clinical use would need approval as a medical device and testing in that hospital.

![Dashboard of the demo hospital](docs/dashboard.jpg)
![A lung CT waiting for the doctor's decision](docs/review.jpg)
![The Assistant answering from the records and from the medical text](docs/assistant.jpg)

All patients in the pictures are made up; the scans are held-out images from public data sets.

## The hospital app

| Section | Pages |
|---|---|
| Hospital | **Dashboard** (what waits, today's appointments, activity), **Patients** (register, search, record), **Appointments** |
| Diagnosis | **New scan** (patient, test, images, AI answer), **Review list** (suspicious first; the doctor agrees, disagrees or orders tests, and signs), **Reports** (PDF, CSV export), **Assistant** |
| System | **Model quality**, **Settings** (hospital header, staff, activity log, backup), **Help** |

- **Two ways in.** *Demo hospital*: 16 made-up patients, private to the visitor, in memory only, deleted after 12 hours without use. *Staff sign-in*: the first person creates the
  administrator; records are kept in one SQLite file, `records/oncovision.db`, on the computer that runs the app. `ONCO_RECORDS` (environment or Streamlit secrets) changes the folder or, set to
  `off`, hides staff sign-in. On Streamlit Community Cloud only the demo is offered, because its disk is wiped on every restart.
- **Assistant.** Answers from the hospital's records ("who should I see first?", "summarise Imran Shaikh"), explains how to do things in the app, and answers medical questions with sources. See [below](#ai-health-assistant-rag).
- **Roles.** Reception sees no medical results, technicians can't sign, only doctors sign, administrators manage staff and settings. Passwords are stored as salted scrypt hashes, five wrong ones
  lock the account for five minutes, and staff are signed out after 30 minutes without a click.
- **Safety in the workflow.** Every report is a *draft* until a doctor signs. Saving needs the patient's agreement to AI reading. A DICOM file with another patient's name raises a warning.
  When the doctor disagrees with the AI, the patient text about the AI's answer is left out of the PDF.
- **Not included:** encryption of the records file, connections to hospital systems (HL7, FHIR, PACS), billing. Put the app behind HTTPS before using it over a network.
- **Code.** `app.py` (menu), `hospital/pages/` (one file per page), `hospital/engine.py` (AI reading), `hospital/store.py` (records), `hospital/report.py` (PDF), `tools/make_demo_records.py` (demo patients).
  `python tests/hospital_app.py` walks through every page for every role, a scan, a signature, the PDF and staff accounts.

## The eight tests

| Module | Input | Classes | Dataset |
|---|---|---|---|
| 🧠 Brain tumor | MRI slice | Glioma, Meningioma, Pituitary, No tumor | Brain Tumor Classification (MRI), S. Bhuvaji et al. |
| 🩹 Skin cancer | Dermoscopy / lesion photo | Benign, Malignant | ISIC archive subset, Fitzpatrick17k, BCN20000 (Barcelona), MILK10k, PAD-UFES-20 (Brazil, phone photos) |
| 🎗️ Breast cancer | Ultrasound | Normal, Benign, Malignant | Whole scan: BUSI (Al-Dhabyani et al., 2020, Egypt), BUS-BRA (Gómez-Flores et al., 2024, Brazil), BUS-UCLM (Spain), BCMID (Egypt). Zoomed-in lump: the same plus BUS-CoT (ultrasoundcases.info and case-report scans) and US3M (Harbin, China) |
| 🫁 Lung cancer | Chest CT slice | Normal, Benign, Malignant | IQ-OTH/NCCD (Iraq) + Chest CT-Scan images + Lung-PET-CT-Dx (China) + NSCLC-Radiomics (Netherlands) + LNDb (Portugal) + MSD lung (USA) |
| 🫘 Kidney tumor | Abdominal CT slice | Tumor, Cyst, Stone, Normal | CT KIDNEY DATASET (Islam et al., 2022, Dhaka), 1,000/class + KiTS19 and KiTS23 (US surgical patients) |
| 🔬 Lung cancer | H&E histopathology | Adenocarcinoma, Squamous cell carcinoma, Benign | LC25000, 1,000/class + LungHist700 (Spain) + WSSS4LUAD (Guangdong, China) + TCGA-UT (US and other hospitals) |
| 🧫 Colon cancer | H&E histopathology | Adenocarcinoma, Benign | LC25000, 1,000/class |
| 👄 Oral cancer | Mouth photo | Oral cancer, Pre-cancer, Benign ulcer, Normal | Shaz-5/oral-cancer-classification + lips/tongue photos (Zenodo) + oral mucosal disease photos (Yu et al., China) + PhotoMOCI (Italy, CC BY-ND) + OralTriD (CC BY) |

Each model is an **EfficientNet** (B0; lung CT and the kidney zoom add a decoder that outlines the tumour, `outline.py`) pretrained on ImageNet and fine-tuned on its dataset
(AdamW, one-cycle LR, class-weighted loss with label smoothing, flips/rotations/crops/colour jitter).
The app shows the predicted class, a combined *cancer probability* with an adjustable alert
threshold, a **Grad-CAM** heatmap, optional test-time augmentation, image upload (multi-file drag-and-drop incl. DICOM, camera, or built-in samples), one combined answer for several images of a patient, with CSV export,
and a model quality page (confusion matrix, training curve, per-class report, leakage report card, calibration,
outside-hospital test and sanity checks). It refuses wrong image types and says "not sure" when it should.

## Results: honest, leakage-free evaluation (Dec 2026)

The full write-up, with figures, is in [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/`).

Most published scores on these eight datasets (often 98–100%) come from splitting **image by image**. These datasets
hold many near-copies: neighbouring slices of one CT scan, several photos of one lesion, or the rotated copies that
LC25000 was built from. An image-level split puts near-copies of the same patient or tissue tile in both training
and test, and the test then measures memory, not diagnosis. Audits published in 2026 show this for
[brain MRI](https://arxiv.org/html/2610.00421v1), [BUSI](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7331273),
[kidney CT](https://zenodo.org/records/23101877), [IQ-OTH/NCCD](https://github.com/Iraqi-ali/iq-oth-nccd-patient-level-benchmark)
and [LC25000](https://github.com/GeorgeBatch/LC25000-clean).

So this project now evaluates the way a clinic would see it:

1. **Group split.** `tools/group_split.py` links images whose 64×64 normalised cross-correlation is ≥ 0.95
   (rotations/flips too for tissue tiles), adds the published LC25000 tile groups and kidney scan groups,
   and splits 80/10/10 **by group**, so no near-copy of a test image is in training.
2. **Everything chosen on validation.** Model (B0, B2 or both), temperature, alert threshold and "not sure"
   cut-off; the test split is scored once.
3. **Uncertainty shown.** 95% intervals resample whole groups (patients/scans), not single images.
4. **Outside-hospital tests** on free datasets the models never saw, after removing near-copies of our own data.
5. **Sanity checks** for shortcuts and for Grad-CAM (see below).

| Module | Model | Old random split | Old model, leak-free part of old test | **New group split** | 95% CI (group bootstrap) | Cancer AUC | Sensitivity | Specificity | Alert threshold | Test images (groups) |
|---|---|---|---|---|---|---|---|---|---|---|
| Brain tumor (MRI) | B0 | 97.0% | 96.1% (n=232) | **93.7%** | 91.2%–96.2% | 0.996 | 98.5% | 97.2% | 0.50 | 431 (375) |
| Skin cancer (dermoscopy, clinical photo) | B0 + B0 (256 px) | 90.3% | 89.7% (n=311) | **80.4%** (harder test since round 12) | 78.5%–82.2% | 0.875 | 91.6% | 56.5% | 0.20 | 2672 (1650) |
| Breast cancer (ultrasound) | 3 × B0 on the whole scan + lump finder + 2 × B0 zoomed in | 91.1% | 91.1% (n=56) | **78.6%** | 73.0%–83.3% | 0.900 | 86.4% | 79.8% | 0.20 | 420 (193) |
| Lung cancer (CT) | 2 × B0 with tumour outline, chosen by display setting + zoomed lungs | 96.3% | 83.3% (n=6) | **83.5%** (four new hospital sets in the test since round 13) | 80.1%–86.7% | 0.909 | 94.0% | 65.6% | 0.20 | 1311 (152) |
| Kidney tumor (CT) | B0 (288 px) + kidney finder + zoomed B0 | 99.8% | 100.0% (n=16) | **81.1%** (279 more US patients since round 13) | 76.8%–84.9% | 0.933 | 92.4% | 71.4% | 0.20 | 965 (93) |
| Lung cancer (histopathology) | B0 + Kaiko ViT-S/8 | 99.7% | 100.0% (n=12) | **87.9%** (TCGA hospitals added in round 13) | 84.3%–91.2% | 1.000 | 99.8% | 100.0% | 0.50 | 1185 (224) |
| Colon cancer (histopathology) | B0 | 100.0% | 100.0% (n=11) | **99.2%** | 98.2%–100.0% | 1.000 | 100.0% | 98.5% | 0.50 | 398 (248) |
| Oral cancer (mouth photo) | B0 + B0 | 75.0% | 74.4% (n=43) | **83.9%** | 75.9%–89.7% | 0.983 | 91.5% | 95.1% | 0.50 | 304 (101) |

**Leakage, calibration and "not sure" answers (test split)**

| Module | Images | Near-copy groups | Old test images with a near-copy in training | Calibration error before → after | Answers given | Accuracy when answering |
|---|---|---|---|---|---|---|
| Brain tumor (MRI) | 4302 | 3733 | 23.3% | 0.041 → 0.050 | 74.5% | 96.9% |
| Skin cancer (dermoscopy) | 26729 | 16492 | 5.8% | 0.032 → 0.027 | 69.3% | 86.9% |
| Breast cancer (ultrasound) | 4196 | 1979 | 29.1% | 0.054 → 0.046 | 72.4% | 87.8% |
| Lung cancer (CT) | 10646 | 1418 | 94.4% | 0.027 → 0.029 | 72.2% | 90.1% |
| Kidney tumor (CT) | 8721 | 1019 | 96.0% | 0.033 → 0.042 | 79.0% | 88.7% |
| Lung cancer (histopathology) | 15490 | 1681 | 96.0% | 0.028 → 0.041 | 70.7% | 96.9% |
| Colon cancer (histopathology) | 3980 | 2488 | 94.5% | 0.029 → 0.006 | 99.5% | 99.5% |
| Oral cancer (mouth photo) | 3331 | 991 | 10.4% | 0.076 → 0.060 | 75.0% | 93.9% |

**5-fold group cross-validation for the small datasets** (`tools/group_cv.py`, EfficientNet-B0, every image tested once; lung CT and breast 8 epochs on both sources, oral 12 on both oral sources)

| Module | 5-fold group CV accuracy | Macro F1 | Cancer AUC | Images |
|---|---|---|---|---|
| Lung cancer (CT) | 84.1% ± 7.6% | 63.5% ± 8.4% | 0.993 ± 0.006 | 1901 |
| Breast cancer (ultrasound) | 83.2% ± 1.4% | 79.3% ± 2.4% | 0.906 ± 0.021 | 2654 (before BUS-UCLM was added; not re-run) |
| Oral cancer (mouth photo) | 78.7% ± 3.5% | 66.2% ± 5.4% | 0.970 ± 0.021 | 592 (before the China photos were added; not re-run) |

**Scores per hospital / data source** (`tools/per_source.py`, same test split as above)

| Module | Source | Test images | Accuracy | Cancer AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| Lung cancer (CT) | IQ-OTH/NCCD (Iraq) | 102 | 84.3% | 0.977 | 90.7% | 100.0% |
| Lung cancer (CT) | Chest CT-Scan images | 88 | 100.0% | 1.000 | 100.0% | 100.0% |
| Breast cancer (ultrasound) | BUSI (Egypt) | 61 | 83.6% | 0.962 | 90.0% | 85.4% |
| Breast cancer (ultrasound) | BUS-BRA (Brazil) | 186 | 87.1% | 0.925 | 90.0% | 81.0% |
| Breast cancer (ultrasound) | BUS-UCLM (Spain) | 96 | 76.0% | 0.850 | 63.2% | 93.5% |
| Breast cancer (ultrasound) | BCMID (Alexandria, Egypt) | 77 | 57.1% | 0.849 | 94.7% | 55.2% |
| Brain tumor (MRI) | Original brain MRI set (mostly T1 contrast) | 291 | 95.2% | 0.994 | 97.7% | 97.2% |
| Brain tumor (MRI) | Bahawal Victoria Hospital, Pakistan (T2) | 140 | 90.7% | – | 100.0% | – |
| Skin cancer (dermoscopy) | Fitzpatrick17k clinical photos | 207 | 90.8% | 0.954 | 98.0% | 65.6% |
| Skin cancer (dermoscopy) | ISIC dermoscopy | 332 | 89.8% | 0.955 | 96.1% | 70.4% |
| Colon cancer (histopathology) | IRCCS Istituto Tumori Bari (Italy) | 198 | 98.5% | 1.000 | 100.0% | 96.9% |
| Colon cancer (histopathology) | LC25000 (USA) | 200 | 100.0% | 1.000 | 100.0% | 100.0% |
| Oral cancer (mouth photo) | Original oral photo set | 45 | 73.3% | 1.000 | 100.0% | 100.0% |
| Oral cancer (mouth photo) | Oral mucosal disease photos (China, Hugging Face) | 104 | 74.0% | 0.975 | 85.1% | 96.7% |
| Oral cancer (mouth photo) | OralTriD lesion photos | 98 | 94.9% | 0.985 | 95.5% | 90.0% |
| Oral cancer (mouth photo) | Oral lips/tongue photos (Zenodo) | 12 | 75.0% | 0.861 | 66.7% | 83.3% |
| Oral cancer (mouth photo) | PhotoMOCI (Palermo, Italy) | 45 | 95.6% | 0.982 | 100.0% | 93.9% |

**Outside-hospital tests** (`tools/external_test.py`). Lung CT and breast are *leave-one-hospital-out*: the old single-source model (IQ-OTH only, BUSI only) scored on the second source before it was merged into training.

| Module | Outside dataset | Images | Cancer AUC outside (ours inside) | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Brain tumor (MRI) | [Br35H (brain MRI, tumour vs no tumour)](https://github.com/Chamoth/DS3) | 2411 | 0.873 (0.996) | 66.0% | 97.7% |
| Breast cancer (ultrasound) | [BUS-BRA (breast ultrasound, Brazil, 1,064 patients; benign vs malignant)](https://zenodo.org/records/8231412) | 1875 | 0.712 (0.972) | 40.9% | 88.6% |
| Lung cancer (CT) | [Chest CT-Scan images (cancer vs normal)](https://github.com/hallowshaw/Lung-Cancer-Prediction-using-CNN-and-Transfer-Learning) | 1000 | 0.812 (1.000) | 96.7% | 56.3% |

*Cancer AUC, sensitivity and specificity treat tumour/malignant (and oral pre-cancer) classes as positive, at the
alert threshold shown, which was chosen on validation to flag at least 95% of validation cancers.*

**What the numbers say.** Brain MRI, skin and the tissue slides hold up: their scores barely move once leakage is
removed. Kidney CT drops 9 points and the old IQ-OTH-only lung CT model about 21, in line with the published audits.
The fix for the weak modules was **a second hospital**, not a bigger network: lung CT went from 75.5% to **91.6%**
(IQ-OTH + Chest CT-Scan images) and breast ultrasound from 74.4% to **84.6%** (BUSI + BUS-BRA). Single-hospital
models transfer badly (breast AUC 0.97 at home, 0.71 on BUS-BRA), which is why both sources are now trained on
together. **Read the lung CT number with care:** the Chest CT-Scan part scores 100% because of a dataset shortcut.
Its normal scans are brighter, larger files from other collections, and 7 plain image statistics tell its normal
from cancer scans 98.5% of the time (balanced, 5-fold). Histogram equalisation did not remove it, so the honest
lung CT number is the IQ-OTH part alone: **84.3%** (was 75.5% before the second source).

**Lung CT benign nodules.** The IQ-OTH benign class has only about 120 images from few patients, and the model
almost never predicted it (1 of 10 test cases). A log-prior boost for that class, chosen on validation
(`RARE` in `tools/calibrate.py`), now catches 7 of 10 and lifts macro F1 from 0.60 to 0.80. Retraining with
class-balanced sampling and equalised images scored worse on validation, so it was not kept.
Oral photos score 83.9% over four classes (304 test images, five sources; round 9). Told as suspicious (cancer or pre-cancer) vs harmless, the class agrees on 92.8% of them. The test set changed each round, so compare rounds on the never-seen Indian photos instead. With both sources, 5-fold group CV gives lung CT 84.1% ± 7.6% (was 78.8%) and breast 83.2% ± 1.4%.

`python tests/evaluate_test_images.py` re-scores the `test_images/` folder with the app's exact pipeline; that
folder and `samples/` are now drawn from the new leak-free test split.

### More hospitals in training (Dec 2026)

A first stress test on four outside sets the models had never seen went badly (`models/external_fresh_before.json`):
brain MRI from Pakistan 21.2%, colon tiles from Germany 50.1%, oral photos 39.3%, skin clinical photos 72.7%. The
models had learned one scanner, stain or camera each. So the free, openly licensed sources were added to training
(each with a leak-free group split, so their test images stay unseen):

| Module | Added to training | Images added | Before (old model on that source) | After (new model, that source's unseen test images) |
|---|---|---|---|---|
| Brain MRI | Bahawal Victoria Hospital, Pakistan, T2 MRI ([7047164](https://zenodo.org/records/7047164)) | 1,275 | 21.2% | **90.7%** (140 images) |
| Skin | Fitzpatrick17k clinical photos, all skin tones ([17470940](https://zenodo.org/records/17470940)) | 2,088 | 72.7% | **88.4%** (207 images, AUC 0.94) |
| Colon tissue | IRCCS Istituto Tumori Bari, Italy ([7109754](https://zenodo.org/records/7109754)) | 1,999 | not tested | **98.5%** (198 images) |
| Oral photos | Lips/tongue photos ([11371663](https://zenodo.org/records/11371663)) | 126 | 39.3% | 6 of 7 (too few to judge) |

"After" uses unseen images from a source the model was trained on, so it is a seen-hospital, new-image score.
These sets publish no patient ids; the near-copy grouping removes repeated slices and tiles but cannot promise
that one patient's images never sit on both sides, so read the brain and colon numbers as upper bounds.

**The honest test is a hospital still never trained on:**

| Module | Never-seen hospital | Before | After |
|---|---|---|---|
| Colon tissue | Kather 2016, Germany ([53169](https://zenodo.org/records/53169)), 1,250 tiles | 50.1%, AUC 0.51 (every tile called cancer) | **82.9%, AUC 0.96** (cancer found 98%, normal tissue correct 68%) |
| Brain MRI | Br35H (tumour vs none), 2,411 images after removing near-copies | AUC 0.910, sensitivity 69% | AUC 0.873, sensitivity 66% (slightly worse) |

Adding an Italian hospital fixed most of the colon failure on a German one. Adding Pakistani T2 scans did not help
on Br35H; the brain model is now one EfficientNet-B0 (the B2 was not retrained on CPU), which may explain part of
the small drop. No second outside set is openly downloadable for skin or oral. The two oral screening-camp sets
found ([SMART, Tamil Nadu community health workers](https://zenodo.org/records/16899860), and
[3,000 phone photos from Sri Lanka](https://zenodo.org/records/10664056)) need an access request from an
institutional email; they are the best next step for the oral model. Cost of the change: our original test sources
moved a little (brain original set 95.2%, ISIC dermoscopy 87.4%), and the wrong-image check now lets 1 of 14
everyday photos through (was 0), because clinical skin photos look more like ordinary photos.

### One more never-seen dataset per module (round 2, Dec 2026)

After the retraining above, each model was scored once more on a real dataset it has never trained on
(`python tools/fresh_external.py --round2 ROOT`, results in `models/external_fresh2.json`; near-copies of our
images removed first; nothing was tuned on these):

| Module | Never-seen dataset | Images | Accuracy there | Cancer AUC | Our own test |
|---|---|---|---|---|---|
| Brain MRI | [Brain Tumor MRI Dataset](https://zenodo.org/records/12735702) test folder (Nickparvar; mostly the figshare set from China) | 855 | **98.6%** | 0.990 | 93.7% |
| Colon tissue | [CRC-VAL-HE-7K](https://zenodo.org/records/1214456) (Kather 2019, Germany), tumour vs normal mucosa | 1,974 | **96.0%** | 0.984 | 99.2% |
| Skin | [MED-NODE](https://github.com/JungleHippo/melanoma-image-classification) clinical photos, melanoma vs naevus (UMCG, Netherlands) | 170 | **73.5%** | 0.850 | 87.8% |
| Breast ultrasound | [Sichuan Cancer Hospital](https://zenodo.org/records/25126723) (China), benign vs malignant | 496 | **72.2%** (71.8% after round 3, 74.0% after round 4, **76.0%** after round 6) | 0.794 (0.835, 0.844, then 0.851) | 84.6% (84.1%, 76.0%, then 78.6%) |

Brain and colon hold up on new data. 456 of the 1,311 brain images were near-copies of our own and were removed;
on the 343 images least like any training image (64×64 correlation below 0.75) the brain model still scores
96.2%. Colon on a second German hospital is far better than the 50.1% before Bari tiles were added. Skin and breast
drop 12 to 15 points: on MED-NODE the model catches 96% of melanomas but calls most naevi suspicious, and on the
Sichuan scans it misreads about half of the benign masses. These two need data from more hospitals before
they can be trusted outside the sets they learned from. No openly downloadable new set was found for kidney CT,
lung CT, lung tissue or oral photos.

### Round 3: chasing 95% on skin and breast (Dec 2026)

Goal: 95% on a hospital never trained on. Breast added BUS-UCLM (Spain, 683 scans, grouped by patient id) and skin
added Derm7pt (1,002 dermoscopy images, Italy). Each was trained twice, with the usual and with much stronger
augmentation (wider crops, colour, blur, grey, erasing; `train.py --strong`), and `tools/pick_variant.py` chose
standard, strong or their average on **validation only**. Sichuan (breast) and MED-NODE (skin) stayed untouched.

| Module | Never-seen test | Before | After round 3 | Kept? |
|---|---|---|---|---|
| Breast | Sichuan Cancer Hospital, 496 scans | 72.2%, AUC 0.794 | 71.8%, AUC 0.835 (cancer found 91%, benign correct 54%) | Yes: better AUC, more hospitals |
| Skin | MED-NODE, 170 clinical photos | 73.5%, AUC 0.850 | 72.9%, AUC 0.820; our own test fell 87.8% → 84.7% | **No**: previous skin model restored |

Neither reached 95%, and more data from the same kinds of sources barely moved them. What would help most:
many more hospitals per module (for example the restricted camp and hospital sets listed above), and per-hospital
threshold calibration done on a small labelled sample from each new hospital before use.

### Round 4: new approaches for skin and breast (Dec 2026)

Same rule: every choice on validation, never on the held-out hospitals (Sichuan for breast, MED-NODE for skin).

| Approach | Breast, Sichuan (never seen) | Skin, MED-NODE (never seen) | Shipped? |
|---|---|---|---|
| Model before this round | 71.8% (AUC 0.835) | 73.5% (AUC 0.850) | |
| More hospitals: + BCMID, Alexandria, Egypt (870 scans, patient-level labels) | **74.0%** (AUC 0.844) | | **Yes** |
| More hospitals: + SD-198 clinical photos (460) | | 61.8% (AUC 0.677) | No, worse |
| Test-time augmentation (no labels needed) | 71.8% | 71.2% | No |
| Frozen ViT-B/16 pretrained on 14M images (ImageNet-21k), blended with our CNN (`tools/fm_probe.py`) | 70.2% | **78.2%** (AUC 0.878) | Not yet: the ViT is 330 MB, too big for the free app |
| A new hospital labels 20% of its images; re-fit a small classifier on frozen features, score on the other 80% (`tools/adapt_eval.py`, 10 repeats) | 77.8% ± 1.4% (cancer vs not) | 78.8% ± 3.6% (cancer vs not) | Recommended practice, not automatic |

(Rows 3 to 6 for breast use the round-3 breast model; numbers in `models/adapt_*.json` and `models/fm_probe_*.json`.)
Breast's own test score fell to 76.0% because its test set now includes BCMID, whose labels are per patient rather
than per image (50.6% there). It was kept because it is the version that does best on the hospital it never saw.
Skin stays on the earlier model. **Neither module is near 95% on a new hospital.** The two levers that moved
the numbers were more hospitals (breast) and stronger pretrained features (skin); a small labelled sample from each
new hospital adds a few points more.

### Round 5: small models and many unseen datasets (Dec 2026)

Goal: 90%+ on unseen data with models small enough for the free app. Everything was chosen on validation; each
unseen set below was scored once per approach. Skin was tested on three sets and breast on two (BrEaST, Poland,
252 scans, is new). "Shipped" is the model in the app now.

| Module | Unseen dataset | Shipped model | + ViT-Tiny blend (22 MB) | + ViT-Small blend (87 MB) | Label-free adaptation (AdaBN + EM) |
|---|---|---|---|---|---|
| Skin | MED-NODE clinical photos (Netherlands), 170 | **73.5%** (AUC 0.85) | 72.9% | 71.8% (AUC 0.86) | 65.9% |
| Skin | SD-198 clinical photos (DermQuest), 460 | **54.4%** (AUC 0.74) | 52.2% | 45.2% (AUC 0.75) | 66.3% |
| Skin | Derm7pt dermoscopy (Italy), 1,002 | **54.6%** (AUC 0.71) | 54.3% | 63.1% (AUC 0.78) | 69.4% |
| Breast | Sichuan Cancer Hospital (China), 496 | **74.0%** (AUC 0.84) | – (validation chose 0%) | 70.8% (AUC 0.82) | 67.7% |
| Breast | BrEaST (Poland, new), 252 | **64.3%** (AUC 0.84) | – (validation chose 0%) | 61.9% (AUC 0.88) | 62.7% |

No approach helped on every set, so the shipped models were not changed. The label-free step (re-estimating
the network's internal statistics and the cancer rate from a batch of the new hospital's unlabelled images,
`tools/unsup_adapt.py`) gave +10 to +15 points on SD-198 and Derm7pt but cost 8 points on MED-NODE. The
ranking quality (AUC 0.71 to 0.88) is better than the accuracy suggests: much of the loss is the cut-off,
because each hospital has a different mix of cases. Testing again and again until one unseen set shows 90% would
turn that set into a tuning set, and the 90% would not hold at the next hospital, so that was not done.
The realistic path to 90% for these two modules is labelled data from many more hospitals, or a short
local calibration at each new site (round 4: about 78% with 20% of a site's images labelled).

### Round 6: better training recipe for skin and breast (Dec 2026)

Upgrades in `train.py`: an exponential moving average of the weights (`--ema`), MixUp/CutMix with class-balanced
batches (`--mix`), and 15 epochs instead of 8. `tools/pick_upgrade.py` compares the shipped model, the upgrade and
all of them averaged on **validation**; the unseen sets were scored afterwards.

| Module | Validation macro F1 (shipped → upgrade) | Our test | Unseen sets (shipped → upgrade) | Shipped? |
|---|---|---|---|---|
| Breast | 0.813 → 0.820 (all three averaged) | 76.0% → **78.6%** | Sichuan 74.0% → **76.0%** (AUC 0.844 → 0.851); BrEaST Poland 64.3% → 64.3% | **Yes** |
| Skin | 0.872 → 0.892 (upgrade alone) | 87.8% → 87.9% | Derm7pt 54.6% → **70.9%**; MED-NODE 73.5% → 65.3%; SD-198 54.4% → 50.4% | No |

The skin upgrade won on validation but lost on two of three unseen sets (its AUC fell on MED-NODE from 0.85 to 0.76),
so the shipped skin model was kept. Shipping it anyway would have meant trusting validation over the clearest
evidence we have about new hospitals; choosing between the two after seeing unseen scores is disclosed here, and
it means those three sets are no longer fully unseen for skin.

### Round 7: a bigger network (Dec 2026)

Skin and breast were retrained as EfficientNet-B2 at 288 px (9M parameters, 36 MB; skin with weight averaging,
breast with weight averaging and MixUp). Medical-pretrained backbones (dermatology or radiology foundation models)
were not usable: they are hosted on Hugging Face or Google Drive, which this build environment blocks.

| Module | Validation macro F1 | Our test | MED-NODE | SD-198 | Derm7pt | Shipped? |
|---|---|---|---|---|---|---|
| Skin, B0 (before) | 0.872 | 87.8% | 73.5% (AUC 0.85) | 54.4% (AUC 0.74) | 54.6% (AUC 0.71) | |
| Skin, **B2** | **0.890** | **90.2%** | **76.5%** (AUC 0.88) | **55.4%** (AUC 0.71) | **67.8%** (AUC 0.76) | **Yes** |

| Breast, 3 × B0 (shipped) | 0.820 | 78.6% | | | | |
| Breast, 3 × B0 + B2 averaged | 0.821 | 77.1% | Sichuan 76.2% (AUC 0.855, was 76.0% / 0.851) | Poland 65.5% (AUC 0.848, was 64.3% / 0.834) | | No: gain within noise, 36 MB more |

The B2 skin model is better on validation, on our own test and on all three unseen sets by accuracy (AUC is a
little lower on SD-198). SD-198 stays weak: its photos are wide clinical shots of mostly Asian skin, unlike any
training source.

### Round 8: more real data for oral and breast (Dec 29, 2026)

Two new real-world sets were found: 1,348 expert-labelled clinic and phone photos of
[oral mucosal disease](https://huggingface.co/datasets/HRruiH/Dataset-of-oral-mucosal-diseases) (Yu et al., China), and
[BUSI-WHU](https://zenodo.org/records/23558392), 927 breast ultrasounds from Wuhan, China (inside the M2-US collection).
The shipped models were scored on both before anything was trained on them:

| Module | Never-seen dataset | Images | Accuracy | Cancer AUC |
|---|---|---|---|---|
| Oral photos (old model) | Oral mucosal disease photos | 1,319 after removing near-copies | 41.6% | 0.794 |
| Breast ultrasound (shipped model) | BUSI-WHU | 927 | 63.0% | 0.782 |

**A leak we caught.** Neither set lists patients, and near-copy grouping was not enough: neighbouring files often show the same
person. A first retrain scored 88.5% (oral) and 84.8% (breast) with such photos on both sides of the split. The split now keeps
patient prefixes, or runs of 10 neighbouring file numbers, together (`tools/group_split.py`), and everything was retrained.

| Module | Our test | Cancer AUC | Sichuan (never seen) | Poland (never seen) | Shipped? |
|---|---|---|---|---|---|
| Oral, B0 on three sources | **84.3%** (191 images; was 75.0% on 60) | 0.964 | | | **Yes** |
| Breast, shipped 3 × B0 | 78.6% | 0.900 | **76.0%** (AUC 0.851) | **64.3%** (AUC 0.834) | Stays |
| Breast, retrained with BUSI-WHU | 80.1% (different test images) | 0.888 | 71.6% (AUC 0.785) | 61.9% (AUC 0.746) | No: worse on both unseen hospitals |

The breast decision used the unseen sets as a veto, so BUSI-WHU stays out of training and is now a third never-seen breast test.
No never-seen oral set is left, so 84.3% is a seen-hospital, new-patient score; expect less in a new clinic, as the 41.6% shows.
File-number runs are a stand-in for patient ids, so a few same-patient photos may still cross the split.
Frozen features from DINOv2-small (oral) and BiomedCLIP (oral and breast), alone or blended, gave no gain beyond noise (tried on the
first split). The 95% goal is not met for oral or breast.

### Round 9: open datasets from Kaggle and Zenodo (Dec 30, 2026)

**Oral: retrained, shipped.** Added [PhotoMOCI](https://www.kaggle.com/datasets/marcoparola7/poci-photographic-oral-cancer-imaging-dataset)
(669 photos, Palermo, Italy) and [OralTriD](https://zenodo.org/records/15702341) (808 photos: leukoplakia, lichen planus, benign ulcers),
split by clinic day or runs of neighbouring files. On those photos the round 8 model cleared only 5% and 11% of harmless ulcers, because it had
no such class, so **Benign ulcer** is now a fourth answer. The
[Karnataka, India photos](https://www.kaggle.com/datasets/mohamedgobara/oral-lesions-malignancy-detection-dataset) were never trained on:

| Suspicious vs harmless, 313 never-seen Indian photos | AUC | Suspicious flagged | Harmless cleared | Correct overall |
|---|---|---|---|---|
| Round 8 model | 0.781 | 94.6% | 35.2% | 63.3% |
| **Round 9 model** | **0.853** | 94.6% | **47.9%** | **70.0%** |

At least 10 of that set's "malignant" photos are labelled lichen planus or leukoplakia elsewhere, so only the alert is scored, not the class.

**Breast: retrained, not shipped.** Five patient-grouped sources were added (4,798 scans): ultrasoundcases.info, published case reports and Thammasat
University Hospital (all via [BUS-CoT](https://www.kaggle.com/datasets/sabast/bus-cot)), [US3M](https://www.kaggle.com/datasets/timesxy/multimodal-breast-ultrasound-dataset-us3m)
(Harbin) and [BUET](https://www.kaggle.com/datasets/jarintasnim090/buet-breast-ultrasound-data) (Dhaka).

| Accuracy (AUC) | Sichuan, never seen | Poland, never seen | Wuhan, never seen | Test images of the five new sources |
|---|---|---|---|---|
| Shipped 3 × B0 | 76.0% (0.851) | 64.3% (0.834) | 63.0% (0.782) | 66.9% (0.741), never seen by it |
| Retrained | 79.0% (0.870) | 64.7% (0.802) | 62.5% (0.758) | 74.2% (0.825), trained on these sources |

It learned its new sources but gave no overall gain on hospitals neither model knows, and it clears fewer harmless lumps in Wuhan (30% vs 52%).
Skipped: request-only sets re-uploaded to Kaggle (Sri Lanka oral photos, UDIAT), and HiSBreast (Vietnam), whose labels describe the patient, not the scan.

### Round 10: find the lump, then zoom in (Dec 30, 2026)

New hospitals were the weak spot, and adding data or bigger networks had not helped. The breast module now works in two steps (`lump.py`,
training code in `tools/lump_training/`): a **lump finder** marks the lump, then two EfficientNet-B0 networks judge benign vs malignant on the
zoomed-in square. That opinion is averaged with the existing whole-scan networks, which still decide whether there is a lump at all.

- Lump finder: trained on outlined scans from BUS-BRA and BUS-UCLM; on validation scans it finds 97% of outlined lumps (Dice 0.88).
- Zoom networks: 7,286 scans from seven sources. BUET (Dhaka) and Thammasat (Thailand), 549 scans, were kept out of training and used
  with the validation split to choose the mix: 76.7% → 80.3% there.

| Never-seen hospital | Scans | Whole scan only | **With zoom (shipped in round 10)** |
|---|---|---|---|
| Sichuan, China | 496 | 76.0% (AUC 0.851) | **77.4%** (0.876) |
| BrEaST, Poland | 252 | 64.3% (0.834) | **66.3%** (0.859) |
| BUSI-WHU, Wuhan, China | 927 | 63.0% (0.782) | **66.5%** (0.807) |
| Average of the three | 1,675 | 67.8% (0.822) | **70.1%** (0.846) |

The average gain is +2.3 points (95% interval 1.1 to 3.5, resampling scans, not patients). These three sets have been scored in earlier rounds, so they are
unseen in training but not a one-time test. Our own test moved 78.6% → 79.0%, which is within noise, and the 30 demo scans went from 23 to 22 right.
When the model answers instead of saying "not sure", it is right on 85% (Sichuan), 77% (Poland) and 77% (Wuhan). **The 90% goal is not met for breast.**
Tried and left out: using the finder to correct "Normal" answers (no gain on held-out scans). A pixel check at a coarser size also found
94 training scans that resemble validation or test scans; the ones viewed were mostly the same machine's screen layout, but at least one BUSI pair looks like the same lump.
All 94 were kept out of the zoom training; the whole-scan networks were trained with them.

### Round 11: aiming for 90% on breast (Dec 31, 2026)

Choices were made on validation plus the two held-out hospitals (Dhaka, Thailand), then scored on the never-seen hospitals.

- **More weight on the zoomed-in view (0.5 → 0.8), shipped.** Accuracy on the held-out scans stays about the same (80.3% → 79.4%), but confidence becomes far more
  reliable: at 90% right, the model can answer 67% of the Dhaka and Thailand scans instead of 42%.
- **Stricter "not sure" rule, shipped.** The model answers only above the cut-off that gave at least 90% right on both validation and the held-out hospitals.
- **Bigger network, not shipped.** EfficientNetV2-S pre-trained on ImageNet-21k, trained on 232 more biopsy-proven lumps
  ([QAMEBI](https://www.kaggle.com/datasets/nazmulxdxd/bus-qamebi-dataset), Iran), gave no accuracy gain on the held-out scans, alone or averaged.

| Never-seen hospital | All scans: round 10 → now | AUC | Scans it answers | **Right when it answers** (round 10) |
|---|---|---|---|---|
| Sichuan, China | 77.4% → **78.0%** | 0.883 | 63% | **87.6%** (85.4%) |
| BrEaST, Poland | 66.3% → **66.7%** | 0.872 | 50% | **78.7%** (76.7%) |
| BUSI-WHU, Wuhan, China | 66.5% → **69.4%** | 0.817 | 46% | **82.4%** (76.7%) |
| Average | 70.1% → **71.4%** | 0.857 | 53% | **82.9%** (79.6%) |

**The 90% goal is not met at never-seen hospitals**, not even on the answered scans. Our own test is 78.6% on all scans and 87.8% on the 72% it answers.
Cost of the change: the cancer alert catches slightly more cancers in Poland and Wuhan but clears fewer harmless lumps (Poland 69% → 58%, Wuhan 52% → 46%, Sichuan 42% → 39%).

### Round 12: new hospitals for every module except breast (Dec 31, 2026)

First the shipped models were scored on hospitals they had never seen. **All four dropped a long way, including lung tissue, whose own test said 99.3%.**
Then the models were retrained with new patients and choices were made on validation only. Patients (or lesions, or slides) never cross between training and test.

| Module | Hospital | Before | Now | How independent is the "now" score? |
|---|---|---|---|---|
| Skin | Buenos Aires, Argentina ([HIBA](https://www.kaggle.com/datasets/sani84/hiba-skin-lesion)), 1,546 photos | 72.1% (80.7% on the 63% it answered) | **84.7%** (93.8% on the 70% it answers), AUC 0.929 | never-seen hospital |
| Skin | MED-NODE, Netherlands, 167 photos | 76.5% | **80.8%** (92.4% on the 55% it answers), AUC 0.902 | never-seen hospital |
| Skin | SD-198 / Derm7pt, 400 each | 56.0% / 66.7% | **76.0% / 80.7%** | never-seen collections |
| Skin | Barcelona (BCN20000) / MILK10k | 67.4% / 75–79% | 75.5% / 83.8% | new lesions, hospital in training |
| Kidney CT | US surgical patients (KiTS) | 46.3% | **75.0%**, tumour AUC 0.59 → 0.86 | new patients, hospital in training |
| Lung tissue | Guangdong, China (WSSS4LUAD) | 31.4% | **98.0%** (55.3% before its slides joined training) | new slides, hospital in training |
| Lung tissue | Spain (LungHist700) | 47.8% | **71.2%**, cancer vs healthy AUC 0.99 | new patients, hospital in training |
| Lung CT | Iran / Chennai, India | 59.6% / 28.1% | unchanged | never-seen hospital |

- **Skin, shipped:** one B0 trained on 19,545 photos (was 4,306). The cost: on the easy ISIC photos it is right on 82.5%; the old model scored 90.2% on its own, mostly ISIC, test.
- **Kidney, shipped:** a B0 on scans cropped to the body, plus a finder that outlines kidney and tumour (`KidneyFinder` in `lump.py`, training code in
  `tools/kidney_training/`). The cost: Dhaka 88.1% (the old model scored 91.0% on its own test).
- **Lung tissue, shipped:** adds 45 Spanish patients and Guangdong slides. The cost: LC25000 96.8% (was 99.3%).
- **Lung CT, not shipped:** neither a retrain with Chennai scans nor a tumour finder trained on 63 outlined patients (MSD lung) helped reliably, so the old model stays.
  In the Iranian set only the non-cancer scans carry printed text, so that score needs care.
- **"Not sure" rule:** the fallback used to be "below 50%", which never fires with two classes. It is now the strictest cut-off that answers 70% of validation images.

**The 95% goal is not met at new hospitals.** The closest is skin in Argentina, 93.8% on the photos the model is willing to answer.
BCN20000, MILK10k (CC BY-NC) and KiTS (CC BY-NC-SA) allow non-commercial use only, and the licences of LungHist700 and WSSS4LUAD copies are unclear, so none of
their images are in this repo or the app. Never-seen scores: `python tools/fresh_external.py --round12 ROOT` (`models/external_fresh4.json`).

### Round 13: new patients from eight more sources (Dec 31, 2026)

The round 12 models were first scored on patients they had never seen. **Brain and colon held up. Kidney, skin phone photos, lung tissue type and lung CT did not.**
Those four were then trained with new patients. Patients never cross between training and test, for lung tissue whole hospitals are kept apart, and choices were made on validation.

| Module | Where | Before | Now | How independent is the "now" score? |
|---|---|---|---|---|
| Brain MRI | Bangladesh ([PMRAM](https://www.kaggle.com/datasets/orvile/pmram-bangladeshi-brain-cancer-mri-dataset)), 1,052 scans | – | **97.2%** (99.6% on the 78% it answers), AUC 0.997 | never-seen hospitals; not retrained |
| Colon tissue | TCGA, 544 tiles, 272 patients, cancer only | – | **93.0%** (96.1% on the 85% it answers) | never-seen hospitals; not retrained |
| Kidney CT | US, KiTS23, 389 slices of new patients | 59.6% | **73.8%** (82.4% on the 76% it answers) | new patients, hospitals in training |
| Kidney CT | US, KiTS19, 180 slices | 75.0% | **77.2%** | new patients, hospitals in training |
| Kidney CT | Dhaka, 396 slices | 88.1% | **90.2%** (96.5% on the 80% it answers) | new scans, hospital in training |
| Skin | Brazil, phone photos (PAD-UFES-20), 229 | 62.4% | **78.2%** | new patients, hospital in training |
| Skin | Argentina (HIBA), 1,545 photos | 84.7% | 84.7% (93.8% on the 71% it answers) | never trained on, but used to veto a candidate (below) |
| Lung tissue | TCGA, 568 tiles from hospitals kept out of training | 57.6% | **79.4%** (cancer itself is found in 99% of tiles) | never-seen hospitals, same collection as training |
| Lung tissue | Spain / Guangdong / LC25000 | 71.2 / 98.0 / 96.8% | 72.7 / 98.0 / 97.9% | new patients, hospital in training |
| Lung CT | China (Lung-PET-CT-Dx), 329 slices | 41.0% | **86.6%** | new patients, hospital in training |
| Lung CT | Netherlands (NSCLC-Radiomics), 457 | 50.3% | **75.7%** | new patients, hospital in training |
| Lung CT | Portugal (LNDb), 80 | 0% | **88.8%** | new patients, hospital in training |
| Lung CT | USA (MSD), 255 | 47.8% | **77.6%** | new patients, hospital in training |
| Lung CT | Iraq (IQ-OTH/NCCD), 102 / Chest CT-Scan images, 88 | 84.3% / 100% | 82.4% / 100% | new scans, hospital in training |
| Lung CT | Chennai, India, 327 | 28.1% | **46.8%** (cancer yes/no 38.5% → 69.1%) | never-seen hospital |
| Lung CT | "Iran" set, 313 | 55.0% | 68.4% (but AUC 0.86 → 0.74) | not independent, see below |

- **A correction to round 12.** Its "75% on US patients" for kidney holds only for the 2019 KiTS patients. On 279 patients added in 2023 the same model was right on about 60% of slices.
- **Copies removed.** 433 of the 1,505 Bangladeshi brain scans copy scans in our training data. They were dropped before scoring.
- **Kidney:** `KidneyZoom` in `lump.py` finds each kidney, zooms in, and a second network judges it at full detail. A small network fitted on validation patients weighs this against the
  whole-slice opinion (`tools/kidney_training/kz*.py`).
- **Skin:** the average of the old model and one retrained with the Brazilian photos. Alone, the retrained one scored best on validation, but it lost 7 points on Argentina's clinic
  photos, so the average was shipped. Argentina therefore took part in one choice and is no longer a fully untouched test.
- **Lung tissue:** retrained with 584 TCGA patients. Telling adenocarcinoma from squamous carcinoma on one small tile stays hard: averaging four tiles of a patient gives 84.5%.
- **Lung CT:** one network now outlines the tumour and names the class together (`outline.py`), trained on patients with expert outlines. Hospitals save slices either in a
  lung display or in a soft-tissue display (lungs black). The first network fell from 80% to 61% on the second kind, so a second one was trained on both, and a small
  brightness check (99.8% right on validation) picks the network for each scan (`DisplayRouter` in `lump.py`, training code in `tools/outline_training/`).
- **The "Iran" set is not a separate hospital.** 51 of its 364 scans copy scans from the Dutch set (matches up to 0.999), so its cancers were probably collected from public data. They were
  removed for the score above, but more slices of the same patients may remain. The display problem was also found by looking at this set.

**The 95% goal is met at new hospitals by brain MRI only.** Colon is close (93.0%, or 96.1% when it answers). Kidney, skin, lung tissue type and above all lung CT are not there yet.
All new training images are free to download, but most allow non-commercial use only. None of those are in this repo or the app; only PAD-UFES-20 photos (CC BY 4.0) may appear
among the similar cases.
Re-score the never-seen sets with `python tools/fresh_external.py --round13 ROOT` (`models/external_fresh5.json`).

### Round 14: fixing the causes of the misses (Jan 1, 2027)

A review of published work and of our own errors gave three reasons for the low scores: the app judged **one picture at a time**, **small tumours** were missed, and some modules knew only
part of what a doctor knows. This round adds no new patients and retrains nothing on the old ones; only a new zoom network for lung CT was trained.

**1. Several images of one patient, one answer** (`trust.combine`, `tools/patient_level.py`). Switch on *These are all images of one patient* in the app.
A tumour shows on a few slices only, so the rule looks at the most suspicious ones, and for CT also at the average slice. Held-out test patients:

| Module | Test patients with / without cancer | Cancer AUC: one image → all images | Cancer found | Cancer-free cleared | Right class |
|---|---|---|---|---|---|
| Kidney CT, whole scan | 57 / 26 | 0.926 → **0.971** | 92% → 98% | 68% → 69% | 79% → 86% |
| Lung CT, whole scan | 54 / 56 | 0.903 → **0.943** | 94% → 96% | 64% → 66% | 83% → 85% |
| Lung CT, only 3 to 5 slices | 492 / 513 small sets | 0.893 → 0.860 | 93% → 98% | 63% → 27% | 83% → 77% |
| Breast ultrasound | 35 / 78 | 0.889 → **0.922** | 84% → 89% | 82% → 71% | 78% → 84% |
| Skin, several photos of a spot | 589 / 389 | 0.864 → **0.881** | 91% → 93% | 53% → 52% | 80% → 81% |
| Lung tissue, several tiles | 194 / 23 | 1.000 → 1.000 | 100% → 100% | 100% → 100% | 88% → 88% |
| Mouth photos | 15 / 12 | 0.982 → **1.000** | 91% → 87% | 95% → 100% | 86% → 93% |
| Brain MRI | 29 / 5 | 0.983 → 0.972 | 95% → 93% | 100% → 100% | 93% → 91% |

*Found and cleared are counted at the app's alert level, which is set on validation to flag 95% of cancers. AUC does not depend on that level.*

- **Healthy scans are rare in these collections.** Nearly everyone in them has cancer. For lung and kidney CT, the tumour-free slices of cancer patients therefore also stand in for a healthy
  scan from the same hospital. They are not truly healthy people, and there are few of them, so the "cleared" numbers are rough.
- **Three to five CT slices are not enough.** They do no better than one slice, and the app says so. Six to twenty slices, spread over the organ, are needed.
- Whole-patient answers help skin and breast a little. For brain and colon they change nothing, and the oral test has only 27 people.

**2. Small lung tumours** (`LungZoom` in `lump.py`, `tools/outline_training/lz*.py`). Each lung is cut out at full detail and a new network says tumour yes or no and outlines it. It was trained on lungs with expert outlines
from four hospitals. It votes on the cancer probability only, with a 40% share chosen on validation.

| Lung CT | Whole slice only (round 13) | With zoomed lungs |
|---|---|---|
| Our test, 1,311 slices: right / AUC | 81.8% / 0.903 | **83.5%** / 0.909 |
| Netherlands / USA / China / Portugal / Iraq | 75.7 / 77.6 / 86.6 / 88.8 / 82.4% | 79.2 / 82.0 / 86.6 / 85.0 / 82.4% |
| **Chennai, India, never seen**, 327 slices: right / AUC | 46.8% / 0.764 | **52.0%** / **0.836** |
| Chennai: cancer yes/no right, cancers found | 69.1%, 70% | 73.4%, 85% |
| "Iran" set (not independent, see round 13), 313 slices: right / AUC | 68.4% / 0.74 | 67.1% / 0.72 |

- Benign nodules are recognised a little less often (78% instead of 84% of 50 test slices).
- The gain is largest at the hospital it never saw. That hospital is still far below the others, and nodules called "benign" there are almost never recognised.
- **The smallest tumours did not improve on test.** Under about 1.5 cm (estimated from the size in the picture), 63% are found at a cancer probability of 50% before and after (validation: 65% → 69%). Medium ones stay at 72–74%, large ones go from 86% to 89%.
  A single slice may simply not show enough; reading the whole scan helps more.

**3. Lung tissue: a second opinion** (`TissuePair` in `lump.py`, `tools/tissue_second_network.py`). A small pathology network, Kaiko ViT-S/8, which Kaiko.ai pre-trained on TCGA slides, votes
next to ours. It stays frozen; only a linear head was fitted on our training tiles, and validation gave it 75% of the vote. Right class on test tiles: **86.2% → 87.9%**. The Spanish hospital rises
from 72.7% to 85.6%, LC25000 to 100%, Guangdong to 99.0%, and TCGA slips from 79.4% to 78.5%. For whole patients it brings no clear gain (87.6%, against 90.8% with our network alone; 217 patients).
Because it was pre-trained on TCGA images, its TCGA score is not fully independent. Its licence allows **non-commercial use only** (`licenses/KAIKO_LICENSE.txt`).

**4. Skin: the patient's own answers** (`trust.with_answers`, `tools/skin_questions.py`). Optional questions: does it itch, grow, hurt, change, bleed, is it raised, plus age and body site.

| PAD-UFES phone photos, held-out patients | Photo alone | Photo + answers |
|---|---|---|
| All 229: right answer / AUC | 78.2% / 0.881 | **83.0%** / **0.925** |
| All 229: cancers found / benign cleared | 93.1% / 69.0% | 90.8% / 78.2% |
| 122 biopsy-confirmed: right answer / AUC | 82.0% / 0.823 | 83.6% / 0.869 |

- The gain is fewer false alarms, not more cancers found. If the photo alone looks suspicious and the answers lower it, the app still tells the person to see a doctor.
- **A trap we avoided.** In this dataset "unknown" answers mark patients who were sent for a biopsy, and 90% of those have cancer. Using "unknown" as a clue gives a false 91%.
  Here it always counts as "no", and the formula was fitted on biopsy-confirmed patients only.

**What did not help:** RadioDino, a network pre-trained on medical scans, on kidney crops (AUC 0.78 alone, no gain together).

## Trust features in the app

- **One answer from several images of a patient** (`trust.combine`, `tools/patient_level.py`): see round 14. The app shows the most suspicious slices, warns when there are too few, and
  lists every image on its own as well.
- **The patient's own answers for skin photos** (`trust.with_answers`): optional, off by default.
- **Wrong-image check** (`tools/build_gate.py`, `trust.Gate`): a frozen ImageNet EfficientNet-B0 plus a
  logistic regression and a Mahalanobis distance. It tells the 8 image types apart (99.0% on held-out
  images), accepts 99% of real test images, and refuses 13 of 14 everyday photos tried (cat, astronaut,
  coffee, text page…); a retina photo still gets through. A wrong image is refused with a pointer to the right module.
  Mouth and skin photos vary more than scans, and the shared cut-off turned away 6.3% and 3.3% of real test photos. Since Jan 2, 2027 each module has its own cut-off, chosen on validation
  and used only when the image type is at least 99% certain. Now 1.3% are turned away in both, the same 13 of 14 everyday photos are refused, and the app adds a caution to unusual photos.
- **Calibrated confidence and "not sure"** (`tools/calibrate.py`): temperature scaling fitted on validation,
  then the app abstains when confidence is below a validation-chosen cut-off or the B0/B2 ensemble disagrees.
  It halves validation errors while answering at least 70% of images; where that is not possible (skin, kidney), it uses the strictest cut-off that still answers 70%. Calibration carried over to test for
  brain, skin and tissue slides; on the small or shifted sets (breast, kidney, lung CT, oral) it did not, which
  [Mehrtens et al. 2025](https://arxiv.org/html/2506.18162v1) also report under distribution shift.
- **Similar training cases** (`tools/build_cases.py`): the three closest confirmed training images in the
  model's own feature space, with their labels; a near-perfect match is flagged as "the model may simply
  recognise it".
- **Leakage report card, calibration plots, outside-hospital score and sanity checks** on the *Model quality* page.
- **Assistant answer checking** (`rag.check_answer`): every sentence of an LLM answer is checked against the
  passages it cited; unsupported sentences and citations to passages it never saw are listed under the answer.

### Sanity checks (`tools/audit_checks.py`)

| Module | Shortcut probe (20 image statistics), balanced accuracy | CNN balanced accuracy | Chance | Grad-CAM rank correlation after randomising last layers |
|---|---|---|---|---|
| Brain tumor (MRI) | 63% (is_png, entropy, width) | 94% | 25% | -0.12 |
| Skin cancer (dermoscopy) | 65% (black border, p75, r_std) | 81% | 50% | 0.04 |
| Breast cancer (ultrasound) | 52% (height, p75, b_std) | 80% | 33% | -0.10 |
| Lung cancer (CT) | 65% (is_png, p1, p25) | 76% | 33% | 0.12 |
| Kidney tumor (CT) | 43% (entropy, is_png, r_mean) | 79% | 25% | -0.10 |
| Lung cancer (histopathology) | 77% (is_png, width, r_mean) | 90% | 33% | -0.03 |
| Colon cancer (histopathology) | 85% (p1, entropy, p75) | 99% | 50% | 0.04 |
| Oral cancer (mouth photo) | 62% (file_kb, is_png, aspect) | 85% | 25% | -0.11 |

A high shortcut probe means the classes differ in how the images were made (size, compression, brightness), not
only in anatomy. On lung CT the probe used to beat the CNN; since round 13 (more hospitals, tumour outlines) the CNN is well ahead. Oral photos show it in part (62% vs 85%): shape and size of the photo alone say a lot about the class, because healthy mouths are often photographed from further away. The brain probe's top feature, PNG files, marks the Pakistani T2 scans (converted from BMP). On the tissue slides the probe is also
high because stain colour and texture genuinely differ between tissue types. All Grad-CAM maps change a lot
when the last layers are randomised (rank correlation 0.12 or lower), so they do reflect what the network learned
([Adebayo et al. 2018](https://arxiv.org/abs/1810.03292)). On lung CT, 21% of the heat falls inside
an automatic lung mask that covers 12% of the image: better than chance, but most attention is
still outside the lungs.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```
Trained weights are in `models/` and sample test images in `samples/`, so the app runs straight away. Click **Open the demo hospital** to look around.

## AI health assistant (RAG)
After each prediction the app explains the result: **what it means, why it happens (causes and risk
factors), symptoms to watch for, recommended next steps, how to take care, and which specialist to consult**.
The **Assistant** page is a chat for the whole hospital. It understands follow-up questions ("and the symptoms?", "when is her appointment?") and simple Hindi in English letters ("aaj kaun aayega?").

| You ask | It answers from |
|---|---|
| "How many scans are waiting?", "Who is coming today?", "Show Imran Shaikh", "What did the doctor decide?" | The records, by fixed rules (`hospital/desk.py`). No AI writes these answers, nothing leaves the computer, and each role sees only what it may see. |
| "How do I sign a report?", "Where do I book a visit?" | A built-in guide, with a button that opens the right page. |
| "What are the symptoms of lung cancer?", "Can it be cured?", "What does a biopsy feel like?", "How much does treatment cost?" | The checked medical text in `knowledge/`, quoted or put into words by the AI service you choose (`hospital/medical.py`). |

- **Privacy:** before a medical question goes to an AI service, registered names, patient and scan numbers, phone numbers and e-mail addresses are taken out. Record answers are never sent.
  Questions in other scripts are not sent at all, because names in them can't be recognised.
- **Free wording:** a small classifier (`hospital/intents.py`, examples in `hospital/intents.json`) recognises what is asked when no fixed rule fits. When it is not sure, the chat offers questions to choose from.
- **Test** (`python tests/assistant_chat.py`, about 40 seconds): facts are compared with the records, reception sees no medical result, names are taken out. On 164 messages written by Llama 3.2 that were not used
  to build it, the first run understood **94 of 122** questions about records and the app (77%) and sent **40 of 42** medical questions to the medical text. After the mistakes were corrected: 105 of 122 and 42 of 42.

How the medical answers work:

- **Knowledge base:** `knowledge/*.md`, one curated file per cancer type, written from NCI, American Cancer
  Society, Mayo Clinic, NIDDK, AAD and NHS pages, plus biopsy, stages, side effects, coping, and paying for treatment in India (listed at the top of each file and shown with every answer).
- **Retrieval**, all free, offline and on CPU:
  1. *Reading model*: a small cross-encoder ([ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), 45 MB,
     Apache-2.0, run by `reranker.py` in plain PyTorch) reads the question together with every passage of the module and scores how well the
     passage answers it. The predicted class, the kind of question (causes, care, doctor…) and the similarity in meaning
     ([WordLlama](https://github.com/dleemiller/WordLlama)) add to the score. Without the model file the app falls back to BM25 + WordLlama + metadata.
  2. *Right text for the result*: passages written for a different class are left out, general questions such as "Why does this happen?" get the
     same text as the panel under the result, and a harmless result never gets the causes or treatment of cancer as its explanation.
     Off-topic questions are refused.
  3. `python tests/rag_eval.py --all` scores retrieval on 30 tuning questions and on two held-out sets that
     were never used for tuning (15, plus 30 written in Dec 2026): hit@1, Recall@3, MRR, off-topic refusal and
     answer support. Results are saved in `models/rag_eval.json`: tuning: hit@1 97%, Recall@3 100%, MRR 0.98; held-out (15): hit@1 93%, Recall@3 100%, MRR 0.97; held-out 2 (30): hit@1 73%, Recall@3 97%, MRR 0.84; off-topic questions refused 100%.
  4. *Answer checking*: each sentence of an AI-written answer is compared with the passages (word overlap, WordLlama similarity, and every number must
     stand in the passages); sentences that are not backed are listed under the answer. It caught 19 of 20 invented claims, but it cannot see a sentence
     that turns a passage around ("most are benign" instead of "some are benign").
- **Are the answers right?** (`tests/rag_answers.py`, Jan 2, 2027: questions in patients' words, each with the fact a right answer must contain; AI answers were also read)

  | Engine | 80 questions (every 2nd one for Gemini and Groq) | 40 kept aside until after the fixes (every 2nd one for Gemini and Groq) | Declined when the text does not cover it |
  |---|---|---|---|
  | Free, knowledge base only | 60 before, **75 of 80** now | 19 before, **34 of 40** on the first run (36 after one more fix, 34 since more topics were added) | shows the closest passage |
  | Groq, GPT-OSS 120B | **40 of 40** | **19 of 20** | 20 of 20 |
  | Google Gemini, mostly 3.1 Flash-Lite | **37 of 37** answered | **10 of 10** answered | 9 of 9 answered |
  | Ollama, Llama 3.2 (3B) | **75 of 80** | not run | 10 of 10 |

  The free Gemini quota ran out during the test (24 of 80 requests got no answer, counting the uncovered questions). "Right" means the key fact is there and nothing contradicts it: Groq also added
  background that is true but not in our sources, and one unsupported remark ("only a minority require chemotherapy"), so AI answers are now told to
  be short. Llama 3.2 made two misleading mistakes ("most solid kidney tumors are benign", "there is no test without the camera"): prefer Gemini or Groq.
- **Answer engines** (pick one on the Assistant or Settings page):

  | Engine | Cost | Setup |
  |---|---|---|
  | Knowledge base only | Free, no key | Nothing. Shows the single best-matching passage, with sources. |
  | Google Gemini | Free API key | Sign in at https://aistudio.google.com/apikey with a Google account, click **Create API key**, copy it. |
  | Groq (GPT-OSS 120B, open model) | Free API key | Sign up at https://console.groq.com/keys, click **Create API Key**, copy it. |
  | Ollama | Free, runs locally | Install from https://ollama.com, run `ollama pull llama3.2`, keep Ollama open, then run the app on the same computer. Does not work on Streamlit Cloud. |
  | Claude (Anthropic) | Paid | Key from https://console.anthropic.com. |

  Paste the key on the Assistant or Settings page, or store it so you don't have to: on Streamlit Cloud open your app's
  **Settings → Secrets** and add `GEMINI_API_KEY = "..."` (or `GROQ_API_KEY`, `ANTHROPIC_API_KEY`); locally,
  put the same line in `.streamlit/secrets.toml` (never commit that file). The app then picks that engine by
  default. Optional overrides: `GEMINI_MODEL`, `GROQ_MODEL`, `OLLAMA_MODEL`, `OLLAMA_HOST`.
  The AI engines read the whole text of the module (about 1,000 words), best passages first, and answer only from it, with [n] citations.
  Services switch models off every few months, so the app asks Gemini and Groq which models the key can use and tries up to three
  (`tests/rag_engines.py` replays wrong keys, retired models, busy services, used-up quotas and cut-off answers). If all fail, the
  app falls back to the free knowledge-base answer. Free tiers have daily limits.
- To extend it, edit or add Markdown files in `knowledge/` (keep the `module:`, `sources:` header and `Tags:` lines).
- **Crisis and emergency messages:** words about suicide or self-harm get a fixed message with helplines (Tele-MANAS 14416 in India), never an AI text;
  danger signs put the urgent-care passage first.
- **Fresh question test of Dec 2026** (`tests/rag_fresh_questions.py`, 31 new questions written in patients' words, 5 off-topic):
  the right section came first for 18 of 26 and was in the top 3 for 25 of 26; 3 of 5 off-topic questions were
  refused. Two fixes followed (everyday words like "eat" or "work" no longer count as a medical match; urgent
  phrases such as "just had a seizure" or "can't breathe" put the urgent-care section first). After them: 20/26
  first, 25/26 top 3, 5/5 refused, with no loss on the older test sets; with the reading model of Jan 2027: 25/26 first, 25/26 top 3, 5/5 refused. This set shaped those fixes, so it is no
  longer an unseen test.
- **Medical review.** Each file has a `reviewed_by:` line. Until a doctor fills it in (e.g.
  `reviewed_by: "Dr A. Kumar (oncologist), 2027-01-10"`), the app says under every answer that the text was checked
  against its sources but not yet signed off by a doctor. The project keeps a section-by-section review checklist for the doctor.

Not medical advice: the assistant gives general information and always points to a specialist.

## Deploy a public link (Streamlit Community Cloud, free)
1. Open the [deploy page with this project filled in](https://share.streamlit.io/deploy?repository=omkararmugam-glitch/Cancer-prediction&branch=main&mainModule=app.py) and sign in with GitHub.
   If the form is empty: repository `omkararmugam-glitch/Cancer-prediction`, branch `main`, main file `app.py`.
2. Optionally pick a short **App URL**, e.g. `oncovision-ai`.
3. Open **Advanced settings**: choose **Python 3.12**. In **Secrets** paste a free [Groq key](https://console.groq.com/keys) (or `GEMINI_API_KEY` with a
   [Gemini key](https://aistudio.google.com/apikey)):
   ```toml
   GROQ_API_KEY = "paste-your-key-here"
   ```
4. Click **Save**, then deploy. The first start installs PyTorch and takes several minutes.
5. Later changes: every push to `main` redeploys automatically. To change the key, open the app's
   **⋮ → Settings → Secrets**. If a build fails, **Manage app** (bottom right) shows the log.

The app keeps the networks of the last five tests in memory: about 2.1 GB after all eight were used, below the 2.7 GB limit of the free hosting.

## Retrain

1. Put the raw datasets in `../data/` with the folder layout listed in `config.py` (or edit the paths there).
   For the published group lists, clone [LC25000-clean](https://github.com/GeorgeBatch/LC25000-clean) and
   [CT-Kidney-Group-Disjoint-Split](https://github.com/hossaincse/CT-Kidney-Group-Disjoint-Split) into `../ext/`.
2. `python prepare_data.py` → the original md5-deduplicated random splits; then `python tools/group_split.py`
   → leakage-free group splits in `splits/` (the random ones are kept in `splits/random/`) and `models/leakage.json`.
   `python tools/score_old_remnant.py OLD_MODELS_DIR` scores old models on the leak-free part of the old test set.
3. Download ImageNet weights from the timm GitHub releases to `../effb0.pth` and `../effb2.pth`
   (`efficientnet_b0_ra-3dd342df.pth`, `efficientnet_b2_ra-bcdf34b7.pth`; old checkpoint format, re-save once with
   `torch.save(torch.load(p, weights_only=False), p)`).
4. `python train.py brain --epochs 8` (any key in `config.py`), and for the B2 models
   `python train.py brain --epochs 12 --arch efficientnet_b2 --img 288 --tag _b2 --weights ../effb2.pth`, then
   `python tools/build_ensemble.py brain`. Tip: on a CPU, set `ONCO_DATA` to a copy of the data resized to
   ~320 px; decoding the full-size images is the bottleneck.
5. `python tools/calibrate.py`, `tools/build_gate.py`, `tools/build_cases.py`, `tools/audit_checks.py`,
   `tools/external_test.py ../ext_data`, `tools/group_cv.py lung breast oral`, `tools/make_test_images.py`,
   and `tools/results_table.py` to print the README tables.

## Adding a new cancer type
Add an entry to `MODULES` in `config.py` (class → image folders, which classes count as cancer),
then run `prepare_data.py` and `train.py <key>`. The app picks it up automatically.

## Limitations
- **Research/education demo, not a medical device.** Do not use for diagnosis.
- The datasets have no patient IDs, so the group split is built from image similarity (plus published group lists
  for LC25000 and kidney CT). A few same-patient images may still cross the split.
- **Dataset shortcuts.** Plain image statistics (file type, brightness, colour) still predict part of the answer in every module, most of all on
  tissue slides (77–85%) and skin (65%, two classes). Lung CT had the worst case; since round 13 the CNN is well ahead of the probe (76% vs 65%).
- Public datasets are small and from few sites. The outside-hospital tests show the expected drop
  (brain MRI AUC 1.00 → 0.91 on Br35H; before merging, lung CT 1.00 → 0.81 on a second chest CT set and
  breast 0.97 → 0.71 on BUS-BRA). Lung CT and breast now train on both sources.
- Kidney CT is right on 74–77% of slices from US patients it never saw. The alert threshold is 0.20: it catches 88–91% of their tumours, but it also
  flags 30–39% of their slices without one.
- Lung CT is right on 79–87% of slices from new patients at hospitals in its training data. At a hospital it never trained on (Chennai, India) it is right on only 52%:
  do not trust it on scans from elsewhere. Tumours under about 1.5 cm are missed in more than a third of slices.
- Whole-patient scores for CT rest on few cancer-free scans (56 for lung, 26 for kidney), most of them tumour-free parts of cancer patients' scans.
- The oral "normal" photos look like stock images, unlike the clinical cancer photos, so the model separates
  them easily. Its real challenge, pre-cancer vs cancer, is still hard: 17 of 61 cancers in the test split are called
  pre-cancer (both raise the alert).
- LC25000 tissue tiles are easy even without leakage (97–100%), so a high score there says little. On real slides from Spain the lung tissue model
  finds cancer well (AUC 0.99) but names the right type of tissue on only 86% of tiles (79% on TCGA hospitals kept out of training).
- The second lung tissue network (Kaiko) may be used for non-commercial purposes only.