# OncoVision: multi-organ cancer detection (Streamlit + PyTorch)

Eight computer-vision models, one Streamlit app:

| Module | Input | Classes | Dataset |
|---|---|---|---|
| 🧠 Brain tumor | MRI slice | Glioma, Meningioma, Pituitary, No tumor | Brain Tumor Classification (MRI), S. Bhuvaji et al. |
| 🩹 Skin cancer | Dermoscopy / lesion photo | Benign, Malignant | ISIC archive subset ("Skin Cancer: Malignant vs Benign") |
| 🎗️ Breast cancer | Ultrasound | Normal, Benign, Malignant | BUSI (Al-Dhabyani et al., 2020) |
| 🫁 Lung cancer | Chest CT slice | Normal, Benign, Malignant | IQ-OTH/NCCD |
| 🫘 Kidney tumor | Abdominal CT slice | Tumor, Cyst, Stone, Normal | CT KIDNEY DATASET (Islam et al., 2022), 1,000/class |
| 🔬 Lung cancer | H&E histopathology | Adenocarcinoma, Squamous cell carcinoma, Benign | LC25000, 1,000/class |
| 🧫 Colon cancer | H&E histopathology | Adenocarcinoma, Benign | LC25000, 1,000/class |
| 👄 Oral cancer | Mouth photo | Oral cancer, Pre-cancer, Normal | Hospital oral-cavity photos (Shaz-5/oral-cancer-classification) |

Each model is an **EfficientNet** (B0, or B2/ensembles for brain, breast, lung CT and oral) pretrained on ImageNet and fine-tuned on its dataset
(AdamW, one-cycle LR, class-weighted loss with label smoothing, flips/rotations/crops/colour jitter).
The app shows the predicted class, a combined *cancer probability* with an adjustable alert
threshold, a **Grad-CAM** heatmap, optional test-time augmentation, image upload (multi-file drag-and-drop incl. DICOM, camera, or built-in samples) with CSV export,
and a performance tab (confusion matrix, training curve, per-class report).

## Test-set results (held-out 10%, never used for training or model selection)

| Module | Model | Accuracy | Macro F1 | Cancer AUC | Sensitivity | Specificity | Alert threshold | Test images |
|---|---|---|---|---|---|---|---|---|
| Brain MRI | B2 + B0 | 97.0% | 96.9% | 0.998 | 98.9% | 100.0% | 0.50 | 305 |
| Skin | B0 | 90.3% | 90.2% | 0.968 | 90.0% | 90.6% | 0.50 | 330 |
| Breast ultrasound | B2 | 91.1% | 91.7% | 0.964 | 90.5% | 89.7% | 0.20 | 79 |
| Lung CT | B2 | 96.3% | 92.8% | 1.000 | 100.0% | 100.0% | 0.50 | 107 |
| Kidney CT | B0 | 99.7% | 99.7% | 1.000 | 99.0% | 100.0% | 0.50 | 396 |
| Lung histopathology | B0 | 99.7% | 99.7% | 1.000 | 100.0% | 100.0% | 0.50 | 298 |
| Colon histopathology | B0 | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 0.50 | 199 |
| Oral photo | B2 + B0 | 75.0% | 62.1% | 1.000 | 95.2% | 100.0% | 0.50 | 48 |

*Cancer AUC / sensitivity / specificity treat the tumor or malignant classes as positive, at the alert threshold shown.*

**Model upgrade (Dec 2026).** Brain, breast, lung CT and oral were retrained with EfficientNet-B2 at 288 px.
`tools/build_ensemble.py` then picks, **using only the validation split**, between the original B0, the B2, or
their average, and picks an alert threshold that flags ≥95% of validation cancers. Test images were never used
for any choice. Test-set change: brain 96.7% → 97.0%, breast 87.3% → 91.1% (cancers caught 85.7% → 90.5%),
lung CT 96.3% → 96.3% (macro-F1 92.3% → 92.8%), oral 77.1% → 75.0% (validation set of 47 images is too small to
choose reliably; pre-cancer vs cancer remains the hard case). `python tests/evaluate_test_images.py` re-scores
the `test_images/` folder with the app's exact pipeline (220/237 = 93%).

**Why not 100%?** The remaining errors are genuinely hard cases: glioma vs meningioma on a single slice, benign vs
malignant breast masses that radiologists also send to biopsy, and pre-cancer vs cancer mouth lesions with only 66
pre-cancer photos to learn from. The 100% modules (kidney, lung and colon tissue) are inflated by near-duplicate
images in their datasets. Reaching 100% here would require training on the test images, which only fakes the score.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```
Trained weights are in `models/` and sample test images in `samples/`, so the app runs straight away.

## AI health assistant (RAG)
After each prediction the app explains the result: **what it means, why it happens (causes and risk
factors), symptoms to watch for, recommended next steps, how to take care, and which specialist to consult**.
An **Ask the assistant** tab answers follow-up questions in a chat.

- **Knowledge base:** `knowledge/*.md`, one curated file per cancer type, written from NCI, American Cancer
  Society, Mayo Clinic, NIDDK, AAD and NHS pages (listed at the top of each file and shown with every answer).
- **Retrieval: hybrid + corrective RAG**, all free and on CPU:
  1. *Hybrid search*: BM25 keyword search, semantic search with
     [WordLlama](https://github.com/dleemiller/WordLlama) embeddings (a 16 MB model that ships inside the pip
     package, so nothing is downloaded), and metadata ranking (predicted class, kind of question: causes, care,
     doctor…). The three rankings are merged with reciprocal rank fusion (RRF).
  2. *Corrective step*: every passage is graded for relevance (meaning similarity plus keyword overlap);
     weak ones are dropped, and if nothing passes the assistant says the answer isn't in the knowledge base
     instead of guessing. Passages written for a different class (e.g. "no tumor" when you ask about glioma)
     are filtered out.
  3. `python tests/rag_eval.py` scores retrieval on 30 tuning questions and `--held-out` on 15 unseen ones
     (93% correct top passage on the held-out set, vs 80% for the earlier TF-IDF version; all off-topic
     questions rejected).
- **Answer engines** (pick one in the sidebar):

  | Engine | Cost | Setup |
  |---|---|---|
  | Knowledge base only | Free, no key | Nothing. Shows the single best-matching passage, with sources. |
  | Google Gemini | Free API key | Sign in at https://aistudio.google.com/apikey with a Google account, click **Create API key**, copy it. |
  | Groq (Llama 3.3 70B) | Free API key | Sign up at https://console.groq.com/keys, click **Create API Key**, copy it. |
  | Ollama | Free, runs locally | Install from https://ollama.com, run `ollama pull llama3.2`, keep Ollama open, then run the app on the same computer. Does not work on Streamlit Cloud. |
  | Claude (Anthropic) | Paid | Key from https://console.anthropic.com. |

  Paste the key into the sidebar, or store it so you don't have to: on Streamlit Cloud open your app's
  **Settings → Secrets** and add `GEMINI_API_KEY = "..."` (or `GROQ_API_KEY`, `ANTHROPIC_API_KEY`); locally,
  put the same line in `.streamlit/secrets.toml` (never commit that file). The app then picks that engine by
  default. Optional overrides: `GEMINI_MODEL`, `GROQ_MODEL`, `OLLAMA_MODEL`, `OLLAMA_HOST`.
  The AI engines answer only from the retrieved passages, with [n] citations; if one fails (bad key, rate
  limit), the app falls back to the free knowledge-base answer. Free tiers have daily limits.
- To extend it, edit or add Markdown files in `knowledge/` (keep the `module:`, `sources:` header and `Tags:` lines).

Not medical advice: the assistant gives general information and always points to a specialist.

## Deploy a public link (Streamlit Community Cloud, free)
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app → Deploy a public app from GitHub**, pick this repo, branch `main`, main file `app.py`.
3. Under *Advanced settings* choose Python 3.12, then **Deploy**. The first build takes a few minutes.

## Retrain

1. Put the raw datasets in `../data/` with the folder layout listed in `config.py` (or edit the paths there).
2. `python prepare_data.py` → de-duplicates images (md5) and writes stratified 80/10/10 splits to `splits/`.
3. Download ImageNet weights to `../effb0.pth`:
   `https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth`
   (old checkpoint format; re-save once with `torch.save(torch.load(p, weights_only=False), p)`).
4. `python train.py brain --epochs 10` (any key in `config.py`: `brain skin breast lung kidney lung_histo colon_histo oral`). Writes `models/<module>.pt` and `.json`.
   On a GPU, raise `--epochs` and consider a larger backbone by changing `ARCH` in `common.py`.

## Adding a new cancer type
Add an entry to `MODULES` in `config.py` (class → image folders, which classes count as cancer),
then run `prepare_data.py` and `train.py <key>`. The app picks it up automatically.

## Limitations
- **Grad-CAM shows shortcut learning in two models** (see `gradcam_examples.png`). The skin model often
  focuses on dermoscopy rulers, which appear more often on malignant ISIC images, and the lung model can
  focus on regions outside the body, which points to scanner/cropping differences between classes in
  IQ-OTH/NCCD. Their test scores therefore overstate real-world performance. Fixes: crop or inpaint rulers,
  crop CT slices to the lung field, train on larger multi-site data (full ISIC 2019/2020, LIDC-IDRI).
- **Research/education demo, not a medical device.** Do not use for diagnosis.
- Public datasets are small and from few sites; expect lower accuracy on other scanners and populations.
- LC25000 was built by augmenting 1,250 original images, so near-copies sit in both train and test and the
  ~100% histopathology scores are inflated. Kidney CT also has several slices per patient.
- The oral "normal" photos look like stock images, unlike the clinical cancer photos, so the model separates
  them easily. Its real challenge, pre-cancer vs cancer, has only 66 pre-cancer images.
- Splits are per image, not per patient. Lung CT has several slices per patient, so its scores are likely optimistic.
- Each model only knows its own modality; it will still answer for an unrelated image.
