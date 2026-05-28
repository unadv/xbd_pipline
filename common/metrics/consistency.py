import numpy as np


def masked_l1(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    if mask01.ndim == 3:
        mask01 = mask01[..., 0]
    if mask01.shape[:2] != a.shape[:2]:
        raise ValueError("mask shape mismatch")
    m = mask01.astype(np.float32)
    n = max(float(m.sum()) * float(a.shape[2]), 1.0)
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).sum() / n)

