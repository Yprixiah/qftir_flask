from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit import Gate
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator

from qftir.synth import QFTIRGenerator, SynthParams


# ============================================================
# Configuration
# ============================================================

DFT_DIR = Path("qftir/data/DFT")

# Use a small power of 2 so the circuit stays readable
BINS = 16

# Pick two molecules to compare
MOL_A = "C2H6"
MOL_B = "C3H8"

# Synthetic spectrum parameters
STD = 25.0
NOISE = 0.02
DRIFT = 0.0

# Simulator shots
SHOTS = 5000


# ============================================================
# Helpers
# ============================================================

def resample(wn, y, bins=BINS):
    wn_new = np.linspace(float(wn.min()), float(wn.max()), bins)
    y_new = np.interp(wn_new, wn, y)
    y_new = np.clip(y_new, 0.0, None)
    return wn_new, y_new


def normalize(v):
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Zero norm vector.")
    return v / n


def build_exec_circuit(psi_ref: np.ndarray, psi_test: np.ndarray) -> QuantumCircuit:
    """
    Executable swap-test circuit:
    - real StatePreparation for both states
    - decomposable / transpile-able for Aer
    """
    n = int(np.log2(len(psi_ref)))

    anc = QuantumRegister(1, "anc")
    ref = QuantumRegister(n, "ref")
    test = QuantumRegister(n, "test")
    c = ClassicalRegister(1, "c")

    qc = QuantumCircuit(anc, ref, test, c)

    # Real state preparation
    qc.append(StatePreparation(psi_ref), ref)
    qc.append(StatePreparation(psi_test), test)

    # Swap test
    qc.h(anc[0])
    for i in range(n):
        qc.cswap(anc[0], ref[i], test[i])
    qc.h(anc[0])

    qc.measure(anc[0], c[0])

    return qc


def build_draw_circuit(n: int) -> QuantumCircuit:
    """
    Clean drawing circuit for publication:
    - dummy labeled boxes instead of full amplitude vectors
    - same swap-test structure
    """
    anc = QuantumRegister(1, "anc")
    ref = QuantumRegister(n, "ref")
    test = QuantumRegister(n, "test")
    c = ClassicalRegister(1, "c")

    qc = QuantumCircuit(anc, ref, test, c)

    # Compact placeholder gates
    # Add a bit of spacing in the labels so boxes widen slightly
    prep_ref = Gate(name="  ref  ", num_qubits=n, params=[])
    prep_test = Gate(name=" test ", num_qubits=n, params=[])

    qc.append(prep_ref, ref)
    qc.append(prep_test, test)

    qc.h(anc[0])
    for i in range(n):
        qc.cswap(anc[0], ref[i], test[i])
    qc.h(anc[0])

    qc.measure(anc[0], c[0])

    return qc


# ============================================================
# Generate spectra
# ============================================================

gen = QFTIRGenerator(DFT_DIR)
params = SynthParams(std=STD, noise=NOISE, drift=DRIFT)

wnA, yA = gen.generate(MOL_A, params)
wnB, yB = gen.generate(MOL_B, params)

wnA, yA = resample(wnA, yA, bins=BINS)
wnB, yB = resample(wnB, yB, bins=BINS)

psi_ref = normalize(yA)
psi_test = normalize(yB)

print(f"molecules: {MOL_A}, {MOL_B}")

# ============================================================
# Classical overlap
# ============================================================

overlap = float(np.dot(psi_ref, psi_test))
predicted_p0 = 0.5 * (1.0 + overlap**2)

print("Classical overlap:", overlap)
print("Predicted swap-test P(0):", predicted_p0)

# ============================================================
# Build circuits
# ============================================================

n = int(np.log2(BINS))

qc_draw = build_draw_circuit(n)
qc_exec = build_exec_circuit(psi_ref, psi_test)

# ============================================================
# Simulate
# ============================================================

sim = AerSimulator()

# Decompose high-level state preparation for backend execution
qc_exec_decomp = qc_exec.decompose(reps=6)
qc_exec_t = transpile(qc_exec_decomp, sim)

job = sim.run(qc_exec_t, shots=SHOTS)
result = job.result()
counts = result.get_counts()

p0 = counts.get("0", 0) / SHOTS

print("Simulated swap-test P(0):", p0)

# ============================================================
# Save clean circuit figure
# ============================================================

fig = qc_draw.draw("mpl")
outfile = f"swap_test_circuit_{MOL_A}_{MOL_B}_{BINS}bins.png"
fig.savefig(outfile, dpi=300, bbox_inches="tight")

print(f"Circuit saved as {outfile}")