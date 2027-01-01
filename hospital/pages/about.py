"""How to use the system, how the AI works, and its limits."""
import streamlit as st

from config import MODULES
from hospital.departments import TESTS, department, test_name
from hospital.parts import SAFETY, head


def show():
    head("Help", "How to use the system, how the AI works, and what it can't do."); st.warning(SAFETY, icon=":material/health_and_safety:")
    use, how, tests = st.tabs(["Daily use", "How the AI works", "Tests and image sources"])
    with use:
        st.markdown("""
1. **Register the patient** (reception). Ask whether AI software may read their images and tick the box.
2. **Take a new scan** (technician). Choose the patient and the test, add the images, and save the result. Upload 6 to 20 slices of a CT scan.
3. **Check the review list** (doctor). Suspicious scans come first. Write the diagnosis and sign. Until then the report says *draft*.
4. **Give the report** to the patient as a PDF and **book the next appointment**.
5. **Ask the assistant** anything in between: "who should I see first?", "summarise Imran Shaikh", "how do I sign a report?", "what are the symptoms of lung cancer?"

| Role | Can open |
|---|---|
| Reception | Patients, appointments and the assistant, no medical results |
| Technician | Patients, new scans, reports, the assistant, model quality |
| Doctor | Everything medical, and is the only one who can sign |
| Administrator | Everything except signing, plus hospital details, staff, activity and backup |

**Where is the data?** The demo hospital lives in memory, only you can open it, and it is deleted after 12 hours without use. With staff sign-in, records are one file on the computer
that runs the app. The app reads the images itself and never sends them to another service. The assistant looks up patients, scans and appointments on this computer. If you choose Groq, Gemini or Claude to write its medical answers,
only the medical question and the AI result go to that service; registered names, patient numbers, phone numbers and e-mail addresses are taken out first.
""")
    with how:
        st.markdown("""
1. A wrong-image check refuses images unlike any training image and points to the right test.
2. One or more neural networks (EfficientNet) give a probability for every possible answer. Breast, kidney and lung CT also get a second look: the lump, each kidney or each lung is cut out and
   judged at full detail. Lung tissue gets a second opinion from a pathology network.
3. Several images of one patient give one combined answer: from the most suspicious slices and from the scan as a whole.
4. The probabilities are calibrated, so "80% confident" means right about 80% of the time.
5. Below a cut-off, or when the networks of a test disagree, the AI says **not sure** instead of guessing.
6. The probabilities of the cancer answers are added up and compared with the warning level.

**How it was tested.** Near-copies (same scan, patient or tissue tile) were grouped and never split between training and test. Every choice was made on validation images, never on the test set.
*Model quality* shows the scores, also for hospitals the AI had never seen.

**Limits**
- The public image sets are small and come from a few hospitals. Accuracy on other scanners or people will be lower.
- The sets have no patient numbers, so a few images of one person may still be on both sides of the split.
- For lung CT and skin, simple things like file size and brightness already predict the answer well, and the AI can use such shortcuts too.
- The second network for lung tissue (Kaiko ViT-S/8 by Kaiko.ai) may be used for non-commercial purposes only.
""")
    with tests:
        for k, m in MODULES.items():
            if k in TESTS:
                st.markdown(f"**{test_name(k)}** ({department(k)}): {m['about']}  \n:gray[Images: {m['source']}]")
