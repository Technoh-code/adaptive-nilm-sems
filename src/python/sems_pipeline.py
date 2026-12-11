# SPDX-License-Identifier: MIT
"""
SEMS host-side draft algorithm.

Reconstructed from:
Nxumalo, A.P. (2026) Smart Energy Management System (SEMS): A Hierarchical
Edge-Computing Framework with Non-Intrusive Load Monitoring and Microgrid
Harmonisation. ERPJ802 Final Report, DUT.

NOTE: This is a draft implementation, not the original submitted source.
The exact 55-feature list from Table 3.2 is not present in the report excerpt.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

FS = 1000.0          # Hz
F0 = 50.0            # Hz
CYCLES = 32
N_WINDOW = int(FS / F0 * CYCLES)   # 640 samples
HARMONICS = range(2, 11)           # h = 2..10, limited by 1 kHz sampling
DEFAULT_TAU = 6.667


# ---------------------------------------------------------------------
# Feature names: 55-dimensional SVI vector
# ---------------------------------------------------------------------

def feature_names() -> list[str]:
    names = [
        "Vrms",
        "Irms",
        "P",
        "S",
        "Q1",
        "PF",
        "DPF",
        "THD_I_pct",
        "THD_V_pct",
        "CrestFactor_I",
    ]

    for h in HARMONICS:
        names.append(f"I_h{h}_rms")
    for h in HARMONICS:
        names.append(f"I_h{h}_phase_rad")
    for h in HARMONICS:
        names.append(f"V_h{h}_rms")
    for h in HARMONICS:
        names.append(f"I_h{h}_ratio_to_I1")

    names += [
        "FormFactor_I",
        "FormFactor_V",
        "I_DC",
        "V_DC",
        "Phase_I1_rad",
        "Phase_V1_rad",
        "Displacement_angle_rad",
        "Q1_over_S",
        "DistortionPower",
    ]

    assert len(names) == 55, len(names)
    return names


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _safe_div(a: float, b: float, eps: float = 1e-12) -> float:
    return float(a / (b + eps))


def _phasor(x: np.ndarray, h: int, fs: float = FS, f0: float = F0) -> complex:
    """DFT phasor at harmonic h. For x = A cos(...), |phasor| = A."""
    n = np.arange(len(x), dtype=float)
    return (2.0 / len(x)) * np.sum(
        x * np.exp(-1j * 2.0 * np.pi * h * f0 * n / fs)
    )


def extract_svi_features(
    v: np.ndarray,
    i: np.ndarray,
    fs: float = FS,
    f0: float = F0,
) -> np.ndarray:
    """
    Extract a 55-dimensional Supply-Voltage-Invariant feature vector.

    The exact composition should be reconciled with the final report Table 3.2.
    """
    v = np.asarray(v, dtype=float)
    i = np.asarray(i, dtype=float)

    if v.shape != i.shape:
        raise ValueError("Voltage and current windows must have equal length.")
    if len(v) < 2:
        raise ValueError("Window too short.")

    Vrms = _rms(v)
    Irms = _rms(i)
    P = float(np.mean(v * i))
    S = Vrms * Irms

    # Fundamental phasors
    V1p = _phasor(v, 1, fs, f0)
    I1p = _phasor(i, 1, fs, f0)

    V1 = V1p / np.sqrt(2.0)   # RMS complex phasor
    I1 = I1p / np.sqrt(2.0)

    S1 = V1 * np.conj(I1)
    P1 = float(np.real(S1))
    Q1 = float(np.imag(S1))

    V1rms = abs(V1)
    I1rms = abs(I1)

    PF = _safe_div(P, S)
    DPF = _safe_div(P1, abs(S1))

    Ih_rms: list[float] = []
    Ih_phase: list[float] = []
    Vh_rms: list[float] = []

    for h in HARMONICS:
        Iph = _phasor(i, h, fs, f0)
        Vph = _phasor(v, h, fs, f0)

        Ih_rms.append(float(abs(Iph) / np.sqrt(2.0)))
        Ih_phase.append(float(np.angle(Iph)))
        Vh_rms.append(float(abs(Vph) / np.sqrt(2.0)))

    THD_I_pct = 100.0 * _safe_div(
        float(np.sqrt(np.sum(np.square(Ih_rms)))), I1rms
    )
    THD_V_pct = 100.0 * _safe_div(
        float(np.sqrt(np.sum(np.square(Vh_rms)))), V1rms
    )

    CrestFactor_I = _safe_div(float(np.max(np.abs(i))), Irms)
    FormFactor_I = _safe_div(Irms, float(np.mean(np.abs(i))))
    FormFactor_V = _safe_div(Vrms, float(np.mean(np.abs(v))))

    I_DC = float(np.mean(i))
    V_DC = float(np.mean(v))

    Phase_I1 = float(np.angle(I1p))
    Phase_V1 = float(np.angle(V1p))
    Displacement_angle = float(np.angle(V1 * np.conj(I1)))

    Q1_over_S = _safe_div(Q1, S)

    DistortionPower = float(
        np.sqrt(max(S * S - P * P - Q1 * Q1, 0.0))
    )

    Ih_ratio = [_safe_div(x, I1rms) for x in Ih_rms]

    feats = [
        Vrms,
        Irms,
        P,
        S,
        Q1,
        PF,
        DPF,
        THD_I_pct,
        THD_V_pct,
        CrestFactor_I,
        *Ih_rms,
        *Ih_phase,
        *Vh_rms,
        *Ih_ratio,
        FormFactor_I,
        FormFactor_V,
        I_DC,
        V_DC,
        Phase_I1,
        Phase_V1,
        Displacement_angle,
        Q1_over_S,
        DistortionPower,
    ]

    out = np.asarray(feats, dtype=float)
    assert out.shape[0] == 55, out.shape
    return out


# ---------------------------------------------------------------------
# Open-set Shrinkage Mahalanobis gate
# ---------------------------------------------------------------------

class ClassConditionalShrinkageMahalanobis:
    def __init__(self, tau: float = DEFAULT_TAU):
        self.tau = float(tau)
        self.models: dict[str, dict[str, np.ndarray]] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        for c in np.unique(y):
            Xc = X[y == c]
            if Xc.shape[0] < 2:
                cov = np.eye(X.shape[1]) * 1e-6
                precision = np.linalg.pinv(cov)
            else:
                lw = LedoitWolf().fit(Xc)
                cov = lw.covariance_
                precision = lw.precision_

            self.models[str(c)] = {
                "mean": Xc.mean(axis=0),
                "cov": cov,
                "precision": precision,
            }

    def distance(self, x: np.ndarray, c: str) -> float:
        m = self.models[str(c)]
        d = np.asarray(x, dtype=float) - m["mean"]
        return float(np.sqrt(d @ m["precision"] @ d.T))

    def min_distance(self, x: np.ndarray) -> float:
        if not self.models:
            raise RuntimeError("Mahalanobis gate has not been fitted.")
        return min(self.distance(x, c) for c in self.models)

    def reject(self, x: np.ndarray) -> bool:
        return self.min_distance(x) > self.tau


# ---------------------------------------------------------------------
# Combined classifier
# ---------------------------------------------------------------------

class SEMSClassifier:
    def __init__(
        self,
        tau: float = DEFAULT_TAU,
        n_estimators: int = 300,
        random_state: int = 42,
    ):
        self.rf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        self.gate = ClassConditionalShrinkageMahalanobis(tau=tau)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.rf.fit(X, y)
        self.gate.fit(X, y)

    def predict(self, x: np.ndarray) -> Tuple[str, float, Optional[float]]:
        """
        Returns:
            label, D_min, confidence
            label = "UNKNOWN" if open-set gate rejects.
            confidence = None if rejected.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        dmin = self.gate.min_distance(x)

        if dmin > self.gate.tau:
            return "UNKNOWN", dmin, None

        proba = self.rf.predict_proba(x.reshape(1, -1))[0]
        idx = int(np.argmax(proba))
        label = str(self.rf.classes_[idx])
        confidence = float(proba[idx])
        return label, dmin, confidence


# ---------------------------------------------------------------------
# Calibration and acquisition
# ---------------------------------------------------------------------

@dataclass
class AffineCalibration:
    v_gain: float = 1.0
    v_offset: float = 0.0
    i_gain: float = 1.0
    i_offset: float = 0.0

    def apply(self, v_raw: float, i_raw: float) -> Tuple[float, float]:
        return (
            self.v_gain * v_raw + self.v_offset,
            self.i_gain * i_raw + self.i_offset,
        )


class SerialDAQ:
    """Reads ASCII lines 'v_raw,i_raw' from the Pico W over USB CDC."""

    def __init__(self, port: str, baud: int = 115200, timeout: float = 1.0):
        import serial  # imported lazily so training works without pyserial
        self.ser = serial.Serial(port, baud, timeout=timeout)

    def read_sample(self) -> Optional[Tuple[float, float]]:
        line = self.ser.readline().decode(errors="ignore").strip()
        if not line:
            return None
        parts = line.split(",")
        if len(parts) != 2:
            return None
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            return None

    def close(self) -> None:
        self.ser.close()


# ---------------------------------------------------------------------
# Streaming event detector
# ---------------------------------------------------------------------

class EventDetector:
    def __init__(
        self,
        fs: float = FS,
        f0: float = F0,
        win_cycles: int = CYCLES,
        pre_cycles: int = 5,
        step_a: float = 0.05,
        cooldown_s: float = 0.5,
    ):
        self.fs = fs
        self.f0 = f0
        self.cycle_len = int(fs / f0)          # 20 samples
        self.win_len = int(win_cycles * self.cycle_len)  # 640
        self.pre_len = int(pre_cycles * self.cycle_len)

        self.step_a = step_a
        self.cooldown_len = int(cooldown_s * fs)

        self.pre_v = deque(maxlen=self.pre_len)
        self.pre_i = deque(maxlen=self.pre_len)
        self.cycle_v = deque(maxlen=self.cycle_len)
        self.cycle_i = deque(maxlen=self.cycle_len)

        self.baseline: Optional[float] = None
        self.cooldown_left = 0

        self.capturing = False
        self.cap_v: list[float] = []
        self.cap_i: list[float] = []
        self.cap_remaining = 0

    def update(self, v: float, i: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        self.pre_v.append(v)
        self.pre_i.append(i)
        self.cycle_v.append(v)
        self.cycle_i.append(i)

        if self.cooldown_left > 0:
            self.cooldown_left -= 1

        if self.capturing:
            self.cap_v.append(v)
            self.cap_i.append(i)
            self.cap_remaining -= 1

            if self.cap_remaining <= 0:
                self.capturing = False
                return np.asarray(self.cap_v, dtype=float), np.asarray(
                    self.cap_i, dtype=float
                )
            return None

        if len(self.cycle_i) < self.cycle_len:
            return None

        i_rms = float(
            np.sqrt(np.mean(np.square(np.asarray(self.cycle_i, dtype=float))))
        )

        if self.baseline is None:
            self.baseline = i_rms
            return None

        delta = i_rms - self.baseline

        # Slowly track baseline when no event is detected.
        if abs(delta) < self.step_a:
            self.baseline = 0.99 * self.baseline + 0.01 * i_rms

        if abs(delta) > self.step_a and self.cooldown_left == 0:
            pre_v = list(self.pre_v)
            pre_i = list(self.pre_i)

            self.cap_v = pre_v[-self.pre_len:]
            self.cap_i = pre_i[-self.pre_len:]
            self.cap_remaining = self.win_len - len(self.cap_v)

            self.capturing = True
            self.cooldown_left = self.cooldown_len
            return None

        return None


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def train_model(
    csv_path: str | Path,
    model_path: str | Path,
    tau: float = DEFAULT_TAU,
) -> None:
    df = pd.read_csv(csv_path)
    names = feature_names()

    missing = [c for c in names if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing feature columns: {missing[:5]} ...")

    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column.")

    X = df[names].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()

    model = SEMSClassifier(tau=tau)
    model.fit(X, y)

    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")
    print(f"Classes: {list(model.rf.classes_)}")
    print(f"Open-set threshold tau_D = {model.gate.tau}")


def calibrate_tau_from_unknowns(
    csv_unknown_path: str | Path,
    model_path: str | Path,
    percentile: float = 99.0,
) -> float:
    """
    Optional: set tau_D from out-of-catalogue calibration events.
    The report uses tau_D = 6.667.
    """
    model: SEMSClassifier = joblib.load(model_path)
    df = pd.read_csv(csv_unknown_path)
    names = feature_names()
    X = df[names].to_numpy(dtype=float)

    dists = np.array([model.gate.min_distance(x) for x in X])
    tau = float(np.percentile(dists, percentile))
    print(f"Calibrated tau_D at {percentile}th percentile: {tau:.4f}")
    return tau


# ---------------------------------------------------------------------
# Live inference
# ---------------------------------------------------------------------

def run_live_inference(
    port: str,
    model_path: str | Path,
    calibration: AffineCalibration,
    tau: Optional[float] = None,
) -> None:
    model: SEMSClassifier = joblib.load(model_path)
    if tau is not None:
        model.gate.tau = float(tau)

    daq = SerialDAQ(port)
    detector = EventDetector()

    print("Listening for switching events. Ctrl+C to stop.")

    try:
        while True:
            sample = daq.read_sample()
            if sample is None:
                continue

            v_raw, i_raw = sample
            v, i = calibration.apply(v_raw, i_raw)

            window = detector.update(v, i)
            if window is None:
                continue

            vw, iw = window
            if len(vw) != N_WINDOW:
                continue

            features = extract_svi_features(vw, iw)
            label, dmin, confidence = model.predict(features)

            if label == "UNKNOWN":
                print(f"UNKNOWN | D_min={dmin:.3f} > tau={model.gate.tau:.3f}")
            else:
                print(
                    f"{label} | D_min={dmin:.3f} | "
                    f"confidence={confidence:.3f}"
                )

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        daq.close()


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="SEMS NILM draft pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--csv", required=True)
    p_train.add_argument("--model", required=True)
    p_train.add_argument("--tau", type=float, default=DEFAULT_TAU)

    p_infer = sub.add_parser("infer")
    p_infer.add_argument("--port", required=True)
    p_infer.add_argument("--model", required=True)
    p_infer.add_argument("--tau", type=float, default=None)
    p_infer.add_argument("--v-gain", type=float, default=1.0)
    p_infer.add_argument("--v-offset", type=float, default=0.0)
    p_infer.add_argument("--i-gain", type=float, default=1.0)
    p_infer.add_argument("--i-offset", type=float, default=0.0)

    args = parser.parse_args()

    if args.cmd == "train":
        train_model(args.csv, args.model, tau=args.tau)

    elif args.cmd == "infer":
        cal = AffineCalibration(
            v_gain=args.v_gain,
            v_offset=args.v_offset,
            i_gain=args.i_gain,
            i_offset=args.i_offset,
        )
        run_live_inference(args.port, args.model, cal, tau=args.tau)


if __name__ == "__main__":
    main()
