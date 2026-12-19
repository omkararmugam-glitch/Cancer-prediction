"""Retrieval eval for the assistant: hit@1 / hit@3 on in-scope questions, rejection of off-topic ones.

usage: python tests/rag_eval.py
"""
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


def run(search):
    h1 = h3 = 0
    misses = []
    for q, m, last, want in IN_SCOPE:
        heads = [c.heading for c, _ in search(q, m, last)]
        good = lambda h: any(w.lower() in h.lower() for w in want.split("|"))  # noqa: E731
        ok1 = bool(heads) and good(heads[0])
        ok3 = any(good(h) for h in heads[:3])
        h1 += ok1
        h3 += ok3
        if not ok1:
            misses.append((q, heads[:2]))
    rejected = sum(not search(q, m, last) for q, m, last in OFF_TOPIC)
    n = len(IN_SCOPE)
    print(f"hit@1 {h1}/{n} ({h1/n:.0%})  hit@3 {h3}/{n} ({h3/n:.0%})  off-topic rejected {rejected}/{len(OFF_TOPIC)}")
    for q, heads in misses:
        print("  miss:", q, "->", heads)
    return h1, h3, rejected


if __name__ == "__main__" and "--held-out" not in sys.argv:
    kb = rag.KnowledgeBase()
    run(lambda q, m, last: kb.search(q, m, last))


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

if __name__ == "__main__" and "--held-out" in sys.argv:
    IN_SCOPE[:] = HELD_OUT
    print("held-out set:")
    run(lambda q, m, last: rag.KnowledgeBase().search(q, m, last))
