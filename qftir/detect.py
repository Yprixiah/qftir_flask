import numpy as np

def overlap(phi: np.ndarray, psi: np.ndarray) -> float:
    return float(np.dot(phi, psi))

def swap_test_p0(overlap_value: float) -> float:
    return 0.5 * (1.0 + overlap_value * overlap_value)

def topk_matches(psi: np.ndarray, templates: dict[str, np.ndarray], k: int = 3):
    scores = []
    for name, phi in templates.items():
        ov = overlap(phi, psi)
        scores.append((name, ov, swap_test_p0(ov)))
    scores.sort(key=lambda t: t[1], reverse=True)
    return scores[:k]