"""What does the user want? A small text classifier for wordings that the fixed rules in desk.py don't know.

It compares a question with the examples in intents.json: staff messages written by Llama 3.2 and checked by hand, and medical questions as counter-examples.
Spelling (letter groups) and meaning (WordLlama) count together. Medical questions must never end here, so the cut-off is strict."""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import rag

FILE = Path(__file__).resolve().parent / "intents.json"
MIN = 0.45  # chosen with tests/assistant_chat.py --tune
WEIGHT, C = 1.5, 20.0


class Intents:
    def __init__(self, embedder=None, examples=None, medical_words=()):
        """medical_words: the vocabulary of the knowledge base. One of them that no staff example uses ("EGFR") makes a question medical."""
        data = examples or json.loads(FILE.read_text(encoding="utf-8")); text = [q for qs in data.values() for q in qs]; want = [k for k, qs in data.items() for _ in qs]
        self.medical = set(medical_words) - {t for k, qs in data.items() if k != "medical" for q in qs for t in rag.tokenize(q)} - rag.KnowledgeBase.GENERIC
        self.emb = embedder; self.letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, lowercase=True).fit(text)
        self.words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b").fit(text)
        with warnings.catch_warnings():  # scikit-learn 1.10 renames C to alpha = 1/C; older ones only know C
            warnings.simplefilter("ignore", FutureWarning); new = "alpha" in LogisticRegression().get_params()
            self.model = LogisticRegression(**({"alpha": 1 / C} if new else {"C": C}), max_iter=2000, class_weight="balanced").fit(self.features(text), want)

    def features(self, text):
        from scipy.sparse import csr_matrix, hstack
        parts = [self.letters.transform(text), self.words.transform(text)]
        if self.emb is not None:
            e = np.asarray(self.emb.embed(list(text)), np.float32); parts.append(csr_matrix(WEIGHT * e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)))
        return hstack(parts).tocsr()

    def scores(self, text):
        return dict(zip(self.model.classes_, self.model.predict_proba(self.features([text]))[0]))

    def of(self, text, scan_open=False):
        """The wish behind a question, or None for a medical or unclear one. Questions about "this scan" weigh more when a scan is open."""
        if self.medical.intersection(rag.tokenize(text)):
            return None
        p = self.scores(text); best = max(p, key=p.get)
        if best != "medical" and not scan_open and best.startswith("s_"):
            return best if p[best] >= MIN + 0.15 else None
        return best if best != "medical" and p[best] >= MIN else None

    def maybe(self, text):
        """Up to two likely wishes behind an unclear question; none when it may well be a medical one."""
        if self.medical.intersection(rag.tokenize(text)):
            return []
        p = self.scores(text); order = sorted(p, key=p.get, reverse=True)
        return [] if p["medical"] >= 0.25 else [w for w in order if w not in ("medical", "other") and p[w] >= 0.12][:2]
