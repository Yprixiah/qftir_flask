import numpy as np

def resample_and_unit_normalize(wn: np.ndarray, y: np.ndarray, bins: int = 512) -> np.ndarray:
    wn_new = np.linspace(float(wn.min()), float(wn.max()), bins)
    y_new = np.interp(wn_new, wn, y)
    y_new = np.clip(y_new, 0.0, None)

    norm = np.linalg.norm(y_new)
    if norm == 0:
        raise ValueError("Zero norm after preprocessing")
    return y_new / norm