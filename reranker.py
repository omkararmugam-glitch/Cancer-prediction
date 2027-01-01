"""Small reading model for the assistant: scores how well a passage answers a question (free, CPU, offline).

cross-encoder/ms-marco-MiniLM-L-6-v2 (Apache-2.0, 22.7 M weights, trained on real web-search questions), stored in half precision as
models/reranker.pt. Written in plain PyTorch, so the app does not need the transformers package."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

MODELS = Path(__file__).resolve().parent / "models"


class Layer(nn.Module):
    def __init__(self, d=384, heads=12, ff=1536):
        super().__init__()
        self.h = heads; self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4)); self.n1 = nn.LayerNorm(d, eps=1e-12)
        self.f1, self.f2, self.n2 = nn.Linear(d, ff), nn.Linear(ff, d), nn.LayerNorm(d, eps=1e-12)

    def forward(self, x, mask):
        b, n, d = x.shape; s = lambda t: t.view(b, n, self.h, d // self.h).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(s(self.q(x)), s(self.k(x)), s(self.v(x)), attn_mask=mask).transpose(1, 2).reshape(b, n, d)
        x = self.n1(x + self.o(a)); return self.n2(x + self.f2(F.gelu(self.f1(x))))


class Reranker(nn.Module):
    def __init__(self, vocab=30522, d=384, layers=6):
        super().__init__()
        self.word, self.pos, self.kind = nn.Embedding(vocab, d), nn.Embedding(512, d), nn.Embedding(2, d)
        self.norm = nn.LayerNorm(d, eps=1e-12); self.layers = nn.ModuleList(Layer(d) for _ in range(layers)); self.pool, self.out = nn.Linear(d, d), nn.Linear(d, 1)

    def forward(self, ids, kind, mask):
        x = self.norm(self.word(ids) + self.pos(torch.arange(ids.shape[1]))[None] + self.kind(kind))
        for layer in self.layers:
            x = layer(x, mask[:, None, None].bool())
        return self.out(torch.tanh(self.pool(x[:, 0])))[:, 0]

    @classmethod
    def load(cls):
        """None when the file or the tokenizers package is missing; the search then works without it."""
        try:
            from tokenizers import Tokenizer
            m = cls(); m.load_state_dict({k: v.float() for k, v in torch.load(MODELS / "reranker.pt", map_location="cpu").items()})
            m.tok = Tokenizer.from_file(str(MODELS / "reranker_tokenizer.json")); m.tok.enable_truncation(384); m.tok.enable_padding(); return m.eval()
        except Exception:
            return None

    @torch.no_grad()
    def score(self, question, passages):
        """One number per passage: above 0 = answers the question, below about -5 = unrelated."""
        e = self.tok.encode_batch([(question, p) for p in passages]); t = lambda a: torch.tensor([getattr(x, a) for x in e])  # noqa: E731
        return self(t("ids"), t("type_ids"), t("attention_mask")).numpy()
