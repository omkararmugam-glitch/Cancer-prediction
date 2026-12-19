"""Near-duplicate detection shared by the leakage audit and the group split.

Each image becomes a 64x64 greyscale vector, mean-centred and unit-normalised, so the dot product of two
vectors is their normalised cross-correlation (NCC; Vangala et al. 2026 use the same test at 0.98).
Rotated and flipped copies (how LC25000 was augmented) are caught by comparing against all 8
rotations/flips of every image.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

SIDE = 64


def vector(path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((SIDE, SIDE), Image.BILINEAR), np.float32)
    a = a.ravel() - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def dihedral(V: np.ndarray) -> list[np.ndarray]:
    """The 8 rotations/flips of each (N, SIDE*SIDE) row, flattened."""
    A = V.reshape(-1, SIDE, SIDE)
    out = []
    for k in range(4):
        R = np.rot90(A, k, axes=(1, 2))
        out += [R.reshape(len(V), -1), R[:, :, ::-1].reshape(len(V), -1)]
    return out


def similarity(A: np.ndarray, B: np.ndarray, rotations: bool = True) -> np.ndarray:
    """(len(A), len(B)) matrix of the highest NCC over the 8 rotations/flips of B."""
    if not rotations:
        return A @ B.T
    S = np.full((len(A), len(B)), -1.0, np.float32)
    for Bt in dihedral(B):
        np.maximum(S, A @ Bt.T, out=S)
    return S


def groups(V: np.ndarray, threshold: float, rotations: bool = True, extra_links=()) -> np.ndarray:
    """Connected components of the 'NCC >= threshold' graph (plus any extra (i, j) links)."""
    n = len(V); parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for s in range(0, n, 1024):
        S = similarity(V[s:s + 1024], V, rotations)
        for i, j in zip(*np.nonzero(S >= threshold)):
            if s + i < j:
                union(s + i, j)
    for i, j in extra_links:
        union(i, j)
    return np.array([find(i) for i in range(n)])
