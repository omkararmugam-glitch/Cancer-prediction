"""Retrieval eval for the assistant.

Three question sets: 30 tuning questions (used while building the retriever), 15 held-out questions
(written after tuning) and 30 more held-out questions written in Dec 2026 together with the metrics below,
before the retriever was run on them. Metrics: hit@1, Recall@3, mean reciprocal rank (MRR), off-topic
refusal rate, and citation support of the free extractive answer (share of its sentences backed by the
cited passage, via rag.check_answer).

usage: python tests/rag_eval.py               # tuning set
       python tests/rag_eval.py --held-out    # both held-out sets
       python tests/rag_eval.py --all --json  # everything, saved to models/rag_eval.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag  # noqa: E402

# (question, module, last prediction, substring expected in the heading of a correct passage)
IN_SCOPE = [
    ("What causes glioma, and is it hereditary?", "brain", "No tumor", "Glioma: causes"),
    ("is glioma genetic", "brain", "Glioma", "Glioma: causes"),
    ("why do meningiomas happen more in women", "brain", "Meningioma", "Meningioma"),
    ("can a pituitary tumor change my hormones", "brain", "Pituitary", "Pituitary"),
    ("can I drive after a seizure", "brain", "Glioma", "self-care"),
    ("I keep getting morning headaches and vomiting", "brain", "No tumor", "symptoms"),
    ("which doctor treats a brain tumor", "brain", "Glioma", "specialist"),
    ("does sunburn cause melanoma", "skin", "Malignant", "causes"),
    ("how do I check my moles", "skin", "Benign", "ABCDE|self-check"),
    ("what sunscreen should I use", "skin", "Benign", "protection"),
    ("who removes a suspicious mole", "skin", "Malignant", "specialist|next steps"),
    ("is a fibroadenoma dangerous", "breast", "Benign", "Benign breast"),
    ("does BRCA increase my risk", "breast", "Malignant", "causes"),
    ("what happens after a suspicious breast ultrasound", "breast", "Malignant", "next steps"),
    ("does smoking cause lung cancer", "lung", "Malignant", "causes"),
    ("I cough up blood", "lung", "Benign", "symptoms"),
    ("is a small lung nodule cancer", "lung", "Benign", "nodules"),
    ("what is squamous cell carcinoma of the lung", "lung_histo", "Squamous cell carcinoma", "Squamous"),
    ("can adenocarcinoma be treated with targeted drugs", "lung_histo", "Adenocarcinoma", "Adenocarcinoma|next steps"),
    ("how much water should I drink for kidney stones", "kidney", "Stone", "stone"),
    ("is a kidney cyst cancer", "kidney", "Cyst", "cyst"),
    ("what increases kidney cancer risk", "kidney", "Tumor", "causes"),
    ("which doctor should I see for a kidney stone", "kidney", "Stone", "specialist"),
    ("what should I eat to avoid colon cancer", "colon_histo", "Benign tissue", "prevention"),
    ("when should I get a colonoscopy", "colon_histo", "Adenocarcinoma", "prevention"),
    ("is there blood in stool with colon cancer", "colon_histo", "Adenocarcinoma", "symptoms"),
    ("does gutka cause mouth cancer", "oral", "Normal", "causes"),
    ("what is a white patch in the mouth", "oral", "Pre-cancer", "Pre-cancerous"),
    ("how do I quit chewing tobacco", "oral", "Oral cancer", "self-care"),
    ("who should I consult for a mouth ulcer that won't heal", "oral", "Oral cancer", "specialist"),
]
OFF_TOPIC = [
    ("what is the capital of france", "skin", "Benign"),
    ("write me a poem about cats", "brain", "Glioma"),
    ("how do I fix my car brakes", "kidney", "Stone"),
    ("who won the football world cup", "lung", "Malignant"),
    ("best laptop for gaming", "oral", "Normal"),
    ("what is the stock price of google", "breast", "Benign"),
]


def run(search, questions=None, name="tuning"):
    questions = IN_SCOPE if questions is None else questions
    h1 = h3 = 0
    rr, support, misses = [], [], []
    for q, m, last, want in questions:
        hits = search(q, m, last)
        heads = [c.heading for c, _ in hits]
        good = lambda h: any(w.lower() in h.lower() for w in want.split("|"))  # noqa: E731
        ok1 = bool(heads) and good(heads[0])
        ok3 = any(good(h) for h in heads[:3])
        h1 += ok1
        h3 += ok3
        rr.append(next((1 / (i + 1) for i, h in enumerate(heads) if good(h)), 0.0))
        if hits:
            support.append(rag.check_answer(rag.extractive_answer(hits), hits)["supported_share"])
        if not ok1:
            misses.append((q, heads[:2]))
    rejected = sum(not search(q, m, last) for q, m, last in OFF_TOPIC)
    n = len(questions)
    res = {"set": name, "questions": n, "hit_at_1": round(h1 / n, 4), "recall_at_3": round(h3 / n, 4),
           "mrr": round(float(sum(rr) / n), 4), "off_topic_refused": round(rejected / len(OFF_TOPIC), 4),
           "answer_sentences_supported": round(float(sum(support) / max(1, len(support))), 4)}
    print(f"[{name}] hit@1 {h1}/{n} ({h1/n:.0%})  recall@3 {h3}/{n} ({h3/n:.0%})  MRR {res['mrr']:.3f}  "
          f"off-topic refused {rejected}/{len(OFF_TOPIC)}  answer support {res['answer_sentences_supported']:.0%}")
    for q, heads in misses:
        print("  miss:", q, "->", heads)
    return res




# Written after tuning, never used to adjust the retriever: an honest held-out check.
HELD_OUT = [
    ("are meningiomas usually benign", "brain", "Meningioma", "Meningioma"),
    ("blurred vision and hormone problems", "brain", "Pituitary", "Pituitary|symptoms"),
    ("should I go to the emergency room after a first seizure", "brain", "Glioma", "urgent|symptoms"),
    ("do tanning beds raise my risk", "skin", "Malignant", "causes"),
    ("a mole that bleeds and itches", "skin", "Benign", "ABCDE"),
    ("does alcohol affect breast cancer", "breast", "Malignant", "causes|self-care"),
    ("what is BI-RADS", "breast", "Malignant", "Malignant breast"),
    ("is radon dangerous for lungs", "lung", "Malignant", "causes"),
    ("who should be screened with low-dose CT", "lung", "Benign", "symptoms"),
    ("can a kidney stone pass on its own", "kidney", "Stone", "stone"),
    ("what is the Bosniak classification", "kidney", "Cyst", "cyst"),
    ("does red meat cause colon cancer", "colon_histo", "Adenocarcinoma", "causes"),
    ("what is Lynch syndrome", "colon_histo", "Adenocarcinoma", "causes|specialist"),
    ("is betel nut harmful", "oral", "Pre-cancer", "causes|Pre-cancerous"),
    ("my mouth won't open fully", "oral", "Pre-cancer", "Pre-cancerous|warning"),
]

# Written in Dec 2026 with the metrics above, before running the retriever on them; never used for tuning.
HELD_OUT_2 = [
    ("can a glioma come back after surgery", "brain", "Glioma", "Glioma|next steps|living"),
    ("what scan comes after an abnormal brain MRI result", "brain", "Meningioma", "next steps"),
    ("does a clear MRI mean my headaches are nothing", "brain", "No tumor", "No tumor"),
    ("which hormone problems does a pituitary adenoma cause", "brain", "Pituitary", "Pituitary"),
    ("who treats a pituitary tumour", "brain", "Pituitary", "specialist"),
    ("what is melanoma", "skin", "Malignant", "Malignant skin"),
    ("are moles on the back more risky", "skin", "Benign", "ABCDE|causes|self-check"),
    ("what happens at a skin biopsy", "skin", "Malignant", "next steps|Biopsy: what happens"),
    ("does fair skin raise skin cancer risk", "skin", "Benign", "causes"),
    ("what does a normal breast ultrasound mean", "breast", "Normal", "Normal breast"),
    ("how do I examine my own breasts", "breast", "Normal", "self-care"),
    ("which doctor do I see for a breast lump", "breast", "Benign", "specialist"),
    ("why do benign breast cysts form", "breast", "Benign", "Benign breast"),
    ("does air pollution cause lung cancer", "lung", "Malignant", "causes"),
    ("I have chest pain and shortness of breath", "lung", "Malignant", "symptoms"),
    ("what tests follow a malignant lung CT", "lung", "Malignant", "next steps"),
    ("who is a pulmonologist", "lung", "Benign", "specialist"),
    ("what does benign lung tissue mean", "lung_histo", "Benign tissue", "Benign lung"),
    ("is lung adenocarcinoma common in non-smokers", "lung_histo", "Adenocarcinoma", "Adenocarcinoma"),
    ("is a simple kidney cyst dangerous", "kidney", "Cyst", "cyst"),
    ("does obesity raise kidney cancer risk", "kidney", "Tumor", "causes"),
    ("blood in urine and flank pain", "kidney", "Tumor", "symptoms"),
    ("what foods prevent kidney stones", "kidney", "Stone", "stone|care"),
    ("what does a normal kidney CT show", "kidney", "Normal", "Normal kidney"),
    ("how is colon adenocarcinoma treated", "colon_histo", "Adenocarcinoma", "next steps"),
    ("does exercise lower colon cancer risk", "colon_histo", "Benign tissue", "prevention|causes"),
    ("which doctor does a colonoscopy", "colon_histo", "Adenocarcinoma", "specialist"),
    ("does HPV cause mouth cancer", "oral", "Oral cancer", "causes"),
    ("red patch in my mouth", "oral", "Pre-cancer", "Pre-cancerous|warning"),
    ("how often should I see a dentist", "oral", "Normal", "self-care|Normal mouth"),
]


if __name__ == "__main__":
    kb = rag.KnowledgeBase()
    search = lambda q, m, last: kb.search(q, m, last)  # noqa: E731
    sets = []
    if "--held-out" not in sys.argv or "--all" in sys.argv:
        sets.append(run(search, IN_SCOPE, "tuning"))
    if "--held-out" in sys.argv or "--all" in sys.argv:
        sets.append(run(search, HELD_OUT, "held-out (15)"))
        sets.append(run(search, HELD_OUT_2, "held-out 2 (30)"))
    if "--json" in sys.argv:
        out = Path(__file__).resolve().parent.parent / "models" / "rag_eval.json"
        out.write_text(json.dumps({"embeddings": kb.emb is not None, "sets": sets}, indent=1))
