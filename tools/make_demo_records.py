"""Build hospital/demo/: made-up patients whose scans are held-out public test images, read once by the app's own engine.

usage: python tools/make_demo_records.py      (run again after a model changes)
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402

from hospital import engine  # noqa: E402
from hospital.store import jpeg  # noqa: E402

A, D, M = "Agree with the AI", "Disagree with the AI", "More tests needed"
# name, sex, age, town, blood, symptoms, history, allergies | module, sample | days ago, hour | decision (None = still waiting), diagnosis, notes
PEOPLE = [
    ("Ravi Kulkarni", "Male", 54, "Pune", "B+", "Headaches for 2 months, one seizure", "High blood pressure", "None", "brain", "glioma_1.jpg", 0, 1, None, "", ""),
    ("Meera Nair", "Female", 47, "Kochi", "O+", "Hard lump in the left breast", "Mother had breast cancer", "Penicillin", "breast", "malignant_2.png", 0, 2, None, "", ""),
    ("Imran Shaikh", "Male", 61, "Mumbai", "A+", "Cough for 3 months, weight loss", "Smoker for 30 years", "None", "lung", "lung_malignant_patient", 0, 3, None, "", ""),
    ("Anita Deshmukh", "Female", 33, "Nashik", "AB+", "Migraine", "None", "None", "brain", "no_tumor_1.jpg", 0, 4, None, "", ""),
    ("Arjun Mehta", "Male", 41, "Ahmedabad", "O-", "Painful sore inside the lip for 5 days", "None", "None", "oral", "benign_ulcer_1.jpg", 1, 3, None, "", ""),
    ("Kavita Joshi", "Female", 29, "Jaipur", "A-", "Mole on the arm, no change", "None", "Dust", "skin", "benign_2.jpg", 1, 5, None, "", ""),
    ("George Fernandes", "Male", 66, "Panaji", "B+", "Blood in the urine", "Diabetes", "None", "kidney", "kidney_tumor_patient", 2, 2, A,
     "Kidney tumour", "Refer to urology. Contrast CT of the chest before surgery."),
    ("Lakshmi Iyer", "Female", 39, "Chennai", "O+", "Small moving lump in the right breast", "None", "None", "breast", "benign_1.png", 3, 3, A,
     "Benign mass", "Ultrasound again in 6 months."),
    ("Farida Khan", "Female", 45, "Hyderabad", "B-", "Pain in the right side and back", "Kidney stone in 2021", "Sulfa drugs", "kidney", "stone_1.jpg", 4, 1, A,
     "Kidney stone", "Pain relief and plenty of water. Urology visit booked."),
    ("Sunita Rao", "Female", 52, "Bengaluru", "A+", "Blood in the stool", "Father had colon cancer", "None", "colon_histo", "adenocarcinoma_1.png", 5, 4, A,
     "Adenocarcinoma of the colon", "Discuss in the tumour board. CT for staging."),
    ("Nisha Verma", "Female", 57, "Lucknow", "O+", "Screening after a lump was felt", "None", "None", "breast", "malignant_1.png", 6, 2, D,
     "Malignant mass, missed by the AI", "The dark area with an uneven edge needs a biopsy. Urgent referral to the breast clinic."),
    ("Thomas Mathew", "Male", 63, "Kottayam", "AB-", "Shortness of breath", "Smoker until 2019", "None", "lung_histo", "squamous_cell_carcinoma_1.jpeg", 8, 3, A,
     "Squamous cell carcinoma of the lung", "Discuss in the tumour board."),
    ("Suresh Yadav", "Male", 58, "Patna", "B+", "White and red patch in the mouth, chews tobacco", "Tobacco for 25 years", "None", "oral", "oral_cancer_1.jpg", 9, 2, A,
     "Suspected oral cancer", "Biopsy of the patch. Help to stop tobacco."),
    ("Pooja Sharma", "Female", 36, "Delhi", "A+", "Blurred vision at the edges, missed periods", "None", "None", "brain", "pituitary_1.png", 10, 4, M,
     "Possible pituitary tumour", "Hormone blood tests and an eye test before a decision."),
    ("Daniel Pinto", "Male", 70, "Mangaluru", "O+", "Dark spot on the back that has grown", "Worked outdoors", "None", "skin", "malignant_1.jpg", 12, 1, A,
     "Suspected melanoma", "Remove the spot with a margin and send it to pathology."),
    ("Vikram Patil", "Male", 49, "Kolhapur", "B+", "Check-up before surgery", "None", "None", "lung", "lung_normal_patient", 13, 3, A, "Normal lungs", "No follow-up needed."),
]


def main():
    out = ROOT / "hospital" / "demo"; out.mkdir(exist_ok=True); people = []
    for f in out.glob("*.jpg"):
        f.unlink()
    for n, (name, sex, age, city, blood, symptoms, history, allergies, key, sample, days, hour, decision, diagnosis, notes) in enumerate(PEOPLE, 1):
        p = ROOT / "samples" / ("patients" if sample.endswith("_patient") else key) / sample
        files = sorted(p.iterdir()) if p.is_dir() else [p]
        images = [(f.name, Image.open(f).convert("RGB")) for f in files]
        res, extra = engine.read_together(key, images) if len(images) > 1 else engine.read_one(key, *images[0])
        assert not res.get("refused"), (name, res)
        pictures = []
        for j, q in enumerate(extra["pictures"]):
            (out / f"{n:02d}_{j}.jpg").write_bytes(jpeg(q["map"], 512))
            pictures.append({"name": q["name"], "caption": q["caption"], "image": str(next(f for f in files if f.name == q["name"]).relative_to(ROOT)),
                             "map": f"{n:02d}_{j}.jpg"})
        people.append({"patient": {"name": name, "sex": sex, "age": age, "city": city, "blood": blood, "symptoms": symptoms, "history": history,
                                   "allergies": allergies}, "days": days, "hour": hour, "result": res, "pictures": pictures,
                       "review": decision and {"decision": decision, "diagnosis": diagnosis, "notes": notes}})
        print(name, key, res["pred"], f"{res['risk']:.0%}", "not sure" if res["unsure"] else "")
    (out / "records.json").write_text(json.dumps(people, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
