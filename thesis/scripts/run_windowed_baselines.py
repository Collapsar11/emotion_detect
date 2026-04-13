#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_audio(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    sr, x = wavfile.read(path)
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / max(np.iinfo(x.dtype).max, 1)
    else:
        x = x.astype(np.float32)
    if sr != target_sr:
        g = np.gcd(sr, target_sr)
        up, down = target_sr // g, sr // g
        x = signal.resample_poly(x, up, down).astype(np.float32)
        sr = target_sr
    return x, sr


def load_imu_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["timestamp_us", "ax", "ay", "az", "gx", "gy", "gz"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"missing imu columns: {miss} in {path}")
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    df["gmag"] = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)
    df["amag"] = np.sqrt(df["ax"] ** 2 + df["ay"] ** 2 + df["az"] ** 2)
    return df


def audio_basic_features(x: np.ndarray, sr: int) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(4, dtype=np.float32)
    rms = np.sqrt(np.mean(x ** 2) + 1e-9)
    zcr = np.mean(np.abs(np.diff(np.sign(x)))) / 2.0 if len(x) > 1 else 0.0
    X = np.abs(np.fft.rfft(x)) + 1e-9
    freqs = np.fft.rfftfreq(len(x), d=1 / sr)
    centroid = float(np.sum(freqs * X) / np.sum(X))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * X) / np.sum(X)))
    return np.asarray([rms, zcr, centroid, bandwidth], dtype=np.float32)


def imu_basic_features(df: pd.DataFrame) -> np.ndarray:
    def stats(v: np.ndarray) -> list[float]:
        return [float(np.mean(v)), float(np.std(v)), float(np.max(v) - np.min(v))]

    feat: list[float] = []
    for col in ["gx", "gy", "gz", "gmag", "amag"]:
        feat += stats(df[col].to_numpy())
    feat.append(float(np.mean(df["gmag"].to_numpy() ** 2)))
    feat.append(float(np.mean(df["amag"].to_numpy() ** 2)))
    return np.asarray(feat, dtype=np.float32)


def extract_features(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in manifest.itertuples(index=False):
        audio, sr = load_audio(str(row.audio_path))
        imu = load_imu_csv(str(row.imu_path))
        a_feat = audio_basic_features(audio, sr)
        i_feat = imu_basic_features(imu)
        out = {
            "sample_id": row.sample_id,
            "label": row.label,
            "subject_id": row.subject_id,
            "session_id": row.session_id if hasattr(row, "session_id") else "",
        }
        for i, v in enumerate(a_feat):
            out[f"a_{i}"] = float(v)
        for i, v in enumerate(i_feat):
            out[f"i_{i}"] = float(v)
        rows.append(out)
    return pd.DataFrame(rows)


def evaluate_split(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    y_col: str = "label",
    split_mode: str = "group",
    group_col: str = "session_id",
    random_state: int = 42,
) -> dict:
    X = feat_df[feature_cols].to_numpy(dtype=np.float32)
    y = feat_df[y_col].astype(str).to_numpy()
    sample_ids = feat_df["sample_id"].astype(str).to_numpy()
    split_effective_mode = split_mode

    if split_mode == "group" and group_col in feat_df.columns:
        groups = feat_df[group_col].astype(str).to_numpy()
        all_labels = set(pd.Series(y).unique().tolist())
        found = False
        tr_idx = te_idx = None
        # Try a few seeds to get train/test class coverage under group constraints.
        for i in range(30):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state + i)
            tr, te = next(gss.split(X, y, groups))
            y_tr = set(pd.Series(y[tr]).unique().tolist())
            y_te = set(pd.Series(y[te]).unique().tolist())
            if y_tr == all_labels and y_te == all_labels:
                tr_idx, te_idx = tr, te
                found = True
                break
        if not found:
            # Fallback: dataset may have too few/too skewed groups for strict group split.
            split_effective_mode = "random_fallback"
            X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
                X, y, sample_ids, test_size=0.2, random_state=random_state, stratify=y
            )
        else:
            X_train, X_test = X[tr_idx], X[te_idx]
            y_train, y_test = y[tr_idx], y[te_idx]
            sid_train, sid_test = sample_ids[tr_idx], sample_ids[te_idx]
    else:
        split_effective_mode = "random"
        X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
            X, y, sample_ids, test_size=0.2, random_state=random_state, stratify=y
        )

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced"),
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    labels = sorted(pd.Series(y).unique().tolist())
    cm = confusion_matrix(y_test, pred, labels=labels)
    report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
    pred_df = pd.DataFrame(
        {
            "sample_id": sid_test,
            "y_true": y_test,
            "y_pred": pred,
        }
    )
    return {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "split_mode": split_effective_mode,
        "group_col": group_col if split_mode == "group" else "",
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "pred_df": pred_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/Users/shiluxin/Desktop/AIOT/project/proposal/thesis/data/windowed_20260403_0403/manifest_windowed.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/shiluxin/Desktop/AIOT/project/proposal/thesis/data/windowed_20260403_0403"),
    )
    parser.add_argument("--split-mode", choices=["group", "random"], default="group")
    parser.add_argument("--group-col", default="session_id")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    feat_df = extract_features(manifest)

    audio_cols = [c for c in feat_df.columns if c.startswith("a_")]
    imu_cols = [c for c in feat_df.columns if c.startswith("i_")]
    fusion_cols = audio_cols + imu_cols

    r_audio = evaluate_split(feat_df, audio_cols, split_mode=args.split_mode, group_col=args.group_col)
    r_imu = evaluate_split(feat_df, imu_cols, split_mode=args.split_mode, group_col=args.group_col)
    r_fusion = evaluate_split(feat_df, fusion_cols, split_mode=args.split_mode, group_col=args.group_col)

    feat_path = args.output_dir / "multimodal_features.csv"
    feat_df.to_csv(feat_path, index=False)

    pred_audio = r_audio.pop("pred_df")
    pred_imu = r_imu.pop("pred_df")
    pred_fusion = r_fusion.pop("pred_df")
    pred_audio.to_csv(args.output_dir / "pred_audio_only.csv", index=False)
    pred_imu.to_csv(args.output_dir / "pred_imu_only.csv", index=False)
    pred_fusion.to_csv(args.output_dir / "pred_early_fusion.csv", index=False)

    summary = {
        "manifest_path": str(args.manifest.resolve()),
        "features_path": str(feat_path.resolve()),
        "n_samples": int(len(feat_df)),
        "n_classes": int(feat_df["label"].nunique()),
        "class_counts": feat_df["label"].value_counts().sort_index().to_dict(),
        "model": "StandardScaler + LogisticRegression(max_iter=3000, class_weight='balanced')",
        "splits": f"{args.split_mode} split (test_size=0.2, random_state=42, group_col={args.group_col})",
        "results": {
            "audio_only": r_audio,
            "imu_only": r_imu,
            "early_fusion": r_fusion,
        },
    }

    summary_path = args.output_dir / "baseline_results.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
