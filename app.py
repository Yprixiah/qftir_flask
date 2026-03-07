from pathlib import Path
from flask import Flask, render_template, request, jsonify
import numpy as np
from scipy.optimize import nnls

from sklearn.linear_model import LogisticRegression

from qftir.synth import QFTIRGenerator, SynthParams

app = Flask(__name__)

BINS = 512
DFT_DIR = Path("qftir/data/DFT")
gen = QFTIRGenerator(DFT_DIR)

# Unmixing params
RIDGE_LAMBDA = 1e-2
PURE_EPS = 0.01

# Global classifier + settings
clf = None
clf_settings = {
    "samples_per_mol": 40,
    "std": 25.0,
    "noise_max": 0.08,
    "drift_range": (0.0, 0.0),
    "seed": 0,
}

# Hosted safety caps for retraining
HOSTED_MAX_SAMPLES_PER_MOL = 20
HOSTED_MAX_NOISE_MAX = 0.08


def resample_raw(wn: np.ndarray, y: np.ndarray, bins: int = BINS):
    wn_plot = np.linspace(float(wn.min()), float(wn.max()), bins)
    y_raw = np.interp(wn_plot, wn, y)
    y_raw = np.clip(y_raw, 0.0, None)
    return wn_plot, y_raw


def unit_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Zero norm vector.")
    return v / n


def overlap(phi: np.ndarray, psi: np.ndarray) -> float:
    return float(np.dot(phi, psi))


def swap_test_p0(ov: float) -> float:
    return 0.5 * (1.0 + ov * ov)


def topk_matches(psi: np.ndarray, templates: dict[str, np.ndarray], k: int = 5):
    rows = []
    for name, phi in templates.items():
        ov = overlap(phi, psi)
        rows.append((name, ov, swap_test_p0(ov)))
    rows.sort(key=lambda t: t[1], reverse=True)
    return rows[:k]


def topk_fractions(mols, frac, k=5):
    est = list(zip(mols, frac.tolist()))
    est.sort(key=lambda t: t[1], reverse=True)
    return [{"mol": m, "fraction": float(f)} for (m, f) in est[:k]]


def generate_two_and_unify(molA: str, molB: str, params: SynthParams):
    wnA, yA = gen.generate(molA, params)
    wnB, yB = gen.generate(molB, params)

    if (len(wnA) != len(wnB)) or (float(wnA[0]) != float(wnB[0])) or (float(wnA[-1]) != float(wnB[-1])):
        yB = np.interp(wnA, wnB, yB)
        wn = wnA
    else:
        wn = wnA

    return wn, yA, yB


# ---- Build templates ----
TEMPLATES_STATE: dict[str, np.ndarray] = {}
TEMPLATES_RAW: dict[str, np.ndarray] = {}

DEFAULT_TEMPLATE_STD = 25.0

for mol in gen.molset.molecules_list:
    wn, y = gen.generate(mol, SynthParams(std=DEFAULT_TEMPLATE_STD, noise=0.0, drift=0.0))
    _, y_raw = resample_raw(wn, y, bins=BINS)
    TEMPLATES_RAW[mol] = y_raw
    TEMPLATES_STATE[mol] = unit_normalize(y_raw)

MOLS_SORTED = sorted(TEMPLATES_STATE.keys())
K = len(MOLS_SORTED)

A_STATE = np.column_stack([TEMPLATES_STATE[m] for m in MOLS_SORTED])
A_RAW = np.column_stack([TEMPLATES_RAW[m] for m in MOLS_SORTED])

ATA = A_STATE.T @ A_STATE
ridge_inv = np.linalg.inv(ATA + RIDGE_LAMBDA * np.eye(K))
ridge_P_STATE = ridge_inv @ A_STATE.T

ATAr = A_RAW.T @ A_RAW
ridge_inv_r = np.linalg.inv(ATAr + RIDGE_LAMBDA * np.eye(K))
ridge_P_RAW = ridge_inv_r @ A_RAW.T


def train_classifier(samples_per_mol: int, std: float, noise_max: float, seed: int):
    rng = np.random.default_rng(seed)
    X_train = []
    y_train = []

    noise_max = float(max(0.0, noise_max))
    samples_per_mol = int(max(5, min(1000, samples_per_mol)))

    for mol in MOLS_SORTED:
        for _ in range(samples_per_mol):
            noise = float(rng.uniform(0.0, noise_max))
            drift = float(rng.uniform(*clf_settings["drift_range"]))
            params = SynthParams(std=float(std), noise=noise, drift=drift)

            wn, y = gen.generate(mol, params)
            _, y_raw = resample_raw(wn, y, bins=BINS)
            psi = unit_normalize(y_raw)

            X_train.append(psi)
            y_train.append(mol)

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)

    model = LogisticRegression(
        solver="lbfgs",
        max_iter=800,
    )
    model.fit(X_train, y_train)
    return model


@app.get("/")
def home():
    return render_template("index.html", molecules=MOLS_SORTED, clf_settings=clf_settings)


@app.get("/api/clf_status")
def clf_status():
    return jsonify({
        "trained": clf is not None,
        "clf_settings": clf_settings,
        "caps": {
            "samples_per_mol": HOSTED_MAX_SAMPLES_PER_MOL,
            "noise_max": HOSTED_MAX_NOISE_MAX,
        }
    })


@app.post("/api/retrain_clf")
def retrain_clf():
    global clf, clf_settings
    try:
        payload = request.get_json(force=True)

        samples_per_mol = int(payload.get("samples_per_mol", clf_settings["samples_per_mol"]))
        noise_max = float(payload.get("noise_max", clf_settings["noise_max"]))

        # hard caps for hosted deployment
        samples_per_mol = max(5, min(HOSTED_MAX_SAMPLES_PER_MOL, samples_per_mol))
        noise_max = max(0.0, min(HOSTED_MAX_NOISE_MAX, noise_max))

        std = float(clf_settings["std"])
        seed = int(clf_settings["seed"])

        print(f"[retrain] requested -> capped: samples_per_mol={samples_per_mol}, noise_max={noise_max}", flush=True)

        clf = train_classifier(samples_per_mol=samples_per_mol, std=std, noise_max=noise_max, seed=seed)
        clf_settings["samples_per_mol"] = samples_per_mol
        clf_settings["noise_max"] = noise_max

        print("[retrain] completed successfully", flush=True)

        return jsonify({
            "ok": True,
            "trained": True,
            "clf_settings": clf_settings,
            "caps": {
                "samples_per_mol": HOSTED_MAX_SAMPLES_PER_MOL,
                "noise_max": HOSTED_MAX_NOISE_MAX,
            }
        })
    except Exception as e:
        print(f"[retrain] failed: {e}", flush=True)
        return jsonify({"ok": False, "error": str(e)}), 400


def estimate_fractions_state(psi_state: np.ndarray):
    c_nnls, _ = nnls(A_STATE, psi_state)
    s = float(c_nnls.sum())
    f_nnls = (c_nnls / s) if s > 0 else c_nnls

    c_r = ridge_P_STATE @ psi_state
    c_r = np.clip(c_r, 0.0, None)
    sr = float(c_r.sum())
    f_r = (c_r / sr) if sr > 0 else c_r
    return f_nnls, f_r


def estimate_fractions_raw(y_raw: np.ndarray):
    c_nnls, _ = nnls(A_RAW, y_raw)
    s = float(c_nnls.sum())
    f_nnls = (c_nnls / s) if s > 0 else c_nnls

    c_r = ridge_P_RAW @ y_raw
    c_r = np.clip(c_r, 0.0, None)
    sr = float(c_r.sum())
    f_r = (c_r / sr) if sr > 0 else c_r
    return f_nnls, f_r


@app.post("/api/generate_detect")
def generate_detect():
    global clf
    try:
        payload = request.get_json(force=True)

        molA = payload["molA"]
        molB = payload["molB"]
        ratio = float(payload.get("ratio", 1.0))
        ratio = max(0.0, min(1.0, ratio))

        std = float(payload.get("std", 25.0))
        noise = float(payload.get("noise", 0.05))
        drift = float(payload.get("drift", 0.0))
        params = SynthParams(std=std, noise=noise, drift=drift)

        wn, yA, yB = generate_two_and_unify(molA, molB, params)
        y = ratio * yA + (1.0 - ratio) * yB

        label = f"{ratio:.2f}×{molA} + {(1.0-ratio):.2f}×{molB}"

        wn_plot, y_raw = resample_raw(wn, y, bins=BINS)
        psi = unit_normalize(y_raw)

        topk = topk_matches(psi, TEMPLATES_STATE, k=5)
        overlap_winner = topk[0][0] if topk else None

        f_nnls_state, f_ridge_state = estimate_fractions_state(psi)
        f_nnls_raw, f_ridge_raw = estimate_fractions_raw(y_raw)

        est_nnls_state = topk_fractions(MOLS_SORTED, f_nnls_state, k=5)
        est_ridge_state = topk_fractions(MOLS_SORTED, f_ridge_state, k=5)
        est_nnls_raw = topk_fractions(MOLS_SORTED, f_nnls_raw, k=5)
        est_ridge_raw = topk_fractions(MOLS_SORTED, f_ridge_raw, k=5)

        is_pure = (ratio >= 1.0 - PURE_EPS) or (ratio <= PURE_EPS)
        pure_id = None

        if is_pure:
            if clf is None:
                pure_id = {
                    "trained": False,
                    "message": "LogReg classifier not trained yet. Click 'Train / Retrain LogReg' to enable Pure-ID.",
                    "overlap_winner": overlap_winner,
                }
            else:
                probs = clf.predict_proba(psi.reshape(1, -1))[0]
                classes = clf.classes_
                order = np.argsort(-probs)
                top3 = [{"mol": str(classes[i]), "prob": float(probs[i])} for i in order[:3]]
                pure_id = {
                    "trained": True,
                    "logreg_top3": top3,
                    "logreg_winner": top3[0]["mol"] if top3 else None,
                    "overlap_winner": overlap_winner,
                    "train_noise_max": float(clf_settings["noise_max"]),
                    "train_samples_per_mol": int(clf_settings["samples_per_mol"]),
                }

        return jsonify({
            "label": label,
            "params": {"std": std, "noise": noise, "drift": drift},
            "ridge_lambda": RIDGE_LAMBDA,
            "ratio": ratio,
            "is_pure": is_pure,
            "pure_id": pure_id,
            "clf_trained": clf is not None,

            "topk": [{"mol": m, "overlap": ov, "p0": p0} for (m, ov, p0) in topk],

            "mixture_estimate_nnls_state": est_nnls_state,
            "mixture_estimate_ridge_state": est_ridge_state,
            "mixture_estimate_nnls_raw": est_nnls_raw,
            "mixture_estimate_ridge_raw": est_ridge_raw,

            "wn": wn_plot.tolist(),
            "y": y_raw.tolist(),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.post("/api/ratio_sweep")
def ratio_sweep():
    try:
        payload = request.get_json(force=True)

        molA = payload["molA"]
        molB = payload["molB"]
        steps = int(payload.get("steps", 41))
        steps = max(5, min(401, steps))

        std = float(payload.get("std", 25.0))
        noise = float(payload.get("noise", 0.05))
        drift = float(payload.get("drift", 0.0))
        params = SynthParams(std=std, noise=noise, drift=drift)

        wn, yA, yB = generate_two_and_unify(molA, molB, params)

        idxA = MOLS_SORTED.index(molA)
        phiA = TEMPLATES_STATE[molA]
        phiB = TEMPLATES_STATE[molB]

        rs = np.linspace(0.0, 1.0, steps)

        nnlsA_state = []
        ridgeA_state = []
        nnlsA_raw = []
        ridgeA_raw = []
        ovA = []
        ovB = []
        winner = []

        for r in rs:
            y = r * yA + (1.0 - r) * yB
            _, y_raw = resample_raw(wn, y, bins=BINS)
            psi = unit_normalize(y_raw)

            ovs_all = (A_STATE.T @ psi)
            winner.append(MOLS_SORTED[int(np.argmax(ovs_all))])

            ovA.append(float(np.dot(phiA, psi)))
            ovB.append(float(np.dot(phiB, psi)))

            f_nnls_s, f_r_s = estimate_fractions_state(psi)
            f_nnls_r, f_r_r = estimate_fractions_raw(y_raw)

            nnlsA_state.append(float(f_nnls_s[idxA]))
            ridgeA_state.append(float(f_r_s[idxA]))
            nnlsA_raw.append(float(f_nnls_r[idxA]))
            ridgeA_raw.append(float(f_r_r[idxA]))

        return jsonify({
            "molA": molA,
            "molB": molB,
            "steps": steps,
            "params": {"std": std, "noise": noise, "drift": drift},
            "ridge_lambda": RIDGE_LAMBDA,
            "r": rs.tolist(),
            "nnls_A_state": nnlsA_state,
            "ridge_A_state": ridgeA_state,
            "nnls_A_raw": nnlsA_raw,
            "ridge_A_raw": ridgeA_raw,
            "overlap_A": ovA,
            "overlap_B": ovB,
            "winner": winner,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.post("/api/noise_sweep")
def noise_sweep():
    try:
        payload = request.get_json(force=True)

        molA = payload["molA"]
        molB = payload["molB"]
        ratio = float(payload.get("ratio", 0.5))
        ratio = max(0.0, min(1.0, ratio))

        std = float(payload.get("std", 25.0))
        drift = float(payload.get("drift", 0.0))

        noise_max = float(payload.get("noise_max", 0.15))
        noise_max = max(0.0, min(1.0, noise_max))

        steps = int(payload.get("steps", 13))
        steps = max(5, min(101, steps))

        trials = int(payload.get("trials", 8))
        trials = max(1, min(50, trials))

        idxA = MOLS_SORTED.index(molA)
        noises = np.linspace(0.0, noise_max, steps)

        mae_nnls_state = []
        mae_ridge_state = []
        mae_nnls_raw = []
        mae_ridge_raw = []

        for nv in noises:
            errs_ns = []
            errs_rs = []
            errs_nr = []
            errs_rr = []

            for _ in range(trials):
                params = SynthParams(std=std, noise=float(nv), drift=drift)
                wn, yA, yB = generate_two_and_unify(molA, molB, params)
                y = ratio * yA + (1.0 - ratio) * yB

                _, y_raw = resample_raw(wn, y, bins=BINS)
                psi = unit_normalize(y_raw)

                f_nnls_s, f_r_s = estimate_fractions_state(psi)
                f_nnls_r, f_r_r = estimate_fractions_raw(y_raw)

                errs_ns.append(abs(float(f_nnls_s[idxA]) - ratio))
                errs_rs.append(abs(float(f_r_s[idxA]) - ratio))
                errs_nr.append(abs(float(f_nnls_r[idxA]) - ratio))
                errs_rr.append(abs(float(f_r_r[idxA]) - ratio))

            mae_nnls_state.append(float(np.mean(errs_ns)))
            mae_ridge_state.append(float(np.mean(errs_rs)))
            mae_nnls_raw.append(float(np.mean(errs_nr)))
            mae_ridge_raw.append(float(np.mean(errs_rr)))

        return jsonify({
            "molA": molA,
            "molB": molB,
            "ratio": ratio,
            "steps": steps,
            "trials": trials,
            "params": {"std": std, "drift": drift},
            "noise_max": noise_max,
            "noise": noises.tolist(),
            "mae_nnls_state": mae_nnls_state,
            "mae_ridge_state": mae_ridge_state,
            "mae_nnls_raw": mae_nnls_raw,
            "mae_ridge_raw": mae_ridge_raw,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)