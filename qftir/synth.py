from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .legacy import molecules as mols
from .legacy import model as m

@dataclass(frozen=True)
class SynthParams:
    std: float = 25.0
    noise: float = 0.05
    drift: float = 0.0

class QFTIRGenerator:
    """
    Loads ORCA .out files and generates synthetic spectra.
    """
    def __init__(self, dft_dir: Path):
        self.dft_dir = Path(dft_dir).resolve()
        if not self.dft_dir.exists():
            raise FileNotFoundError(f"DFT directory not found: {self.dft_dir}")

        # DFT_Molset in your legacy code expects data/DFT relative paths.
        # We’ll temporarily set cwd or patch paths cleanly in the next step if needed.
        self.molset = mols.DFT_Molset()

    def generate(self, molecule: str, params: SynthParams) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (wn_cm1, intensity)
        """
        if molecule not in self.molset.molecules_list:
            raise ValueError(f"Unknown molecule '{molecule}'. Available: {self.molset.molecules_list}")

        modes = self.molset.molecules_data[molecule]

        p = {"STD": float(params.std), "Noise": float(params.noise), "Drift": float(params.drift)}
        S = m.DFT_Spectrum(molecule, modes, p)

        wn = S.spectrum_data["WN (cm-1)"].to_numpy()
        y  = S.spectrum_data["input"].to_numpy(dtype=float)
        return wn, y