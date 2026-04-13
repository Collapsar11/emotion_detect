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


def mark_calibration_samples(manifest: pd.DataFrame, calm_label: str, per_subject: int, seed: int) -> pd.DataFrame:
    df = manifest.copy()
    df["is_calibration"] = pd.to_numeric(df.get("is_calibration", 0), errors="coerce").fillna(0).astype(int)
    rng = np.random.default_rng(seed)
    subjects = sorted(df["subject_id"].astype(str).unique().tolist())
    for sid in subjects:
        idx = df.index[(df["subject_id"].astype(str) == sid) & (df["label"].astype(str) == calm_label)].tolist()
        if not idx:
            continue
        k = min(per_subject, len(idx))
        chosen = rng.choice(np.asarray(idx), size=k, replace=False)
        df.loc[chosen, "is_calibration"] = 1
    return df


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
            "is_calibration": int(row.is_calibration),
        }
        for i, v in enumerate(a_feat):
            out[f"a_{i}"] = float(v)
        for i, v in enumerate(i_feat):
            out[f"i_{i}"] = float(v)
        rows.append(out)
    return pd.DataFrame(rows)


def attach_delta_features(feature_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    calib = feature_df[feature_df["is_calibration"] == 1].copy()
    if calib.empty:
        raise ValueError("no calibration samples found")
    baseline = calib.groupby("subject_id", as_index=False)[cols].mean()
    baseline = baseline.rename(columns={c: f"{c}_base" for c in cols})
    merged = feature_df.merge(baseline, on="subject_id", how="left")
    for c in cols:
        merged[f"{c}_delta"] = merged[c] - merged[f"{c}_base"]
    return merged


def evaluate_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    split_mode: str = "group",
    group_col: str = "session_id",
    seed: int = 42,
) -> dict:
    eval_df = df[df["is_calibration"] == 0].copy()
    X = eval_df[feature_cols].to_numpy(dtype=np.float32)
    y = eval_df["label"].astype(str).to_numpy()
    sample_ids = eval_df["sample_id"].astype(str).to_numpy()
    split_effective_mode = split_mode

    if split_mode == "group" and group_col in eval_df.columns:
        groups = eval_df[group_col].astype(str).to_numpy()
        all_labels = set(pd.Series(y).unique().tolist())
        found = False
        tr_idx = te_idx = None
        for i in range(30):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + i)
            tr, te = next(gss.split(X, y, groups))
            y_tr = set(pd.Series(y[tr]).unique().tolist())
            y_te = set(pd.Series(y[te]).unique().tolist())
            if y_tr == all_labels and y_te == all_labels:
                tr_idx, te_idx = tr, te
                found = True
                break
        if not found:
            split_effective_mode = "random_fallback"
            X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
                X, y, sample_ids, test_size=0.2, random_state=seed, stratify=y
            )
        else:
            X_train, X_test = X[tr_idx], X[te_idx]
            y_train, y_test = y[tr_idx], y[te_idx]
            sid_train, sid_test = sample_ids[tr_idx], sample_ids[te_idx]
    else:
        split_effective_mode = "random"
        X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
            X, y, sample_ids, test_size=0.2, random_state=seed, stratify=y
        )
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    labels = sorted(pd.Series(y).unique().tolist())
    cm = confusion_matrix(y_test, pred, labels=labels)
    report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
    pred_df = pd.DataFrame({"sample_id": sid_test, "y_true": y_test, "y_pred": pred})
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
    parser.add_argument("--calm-label", default="calm")
    parser.add_argument("--calibration-per-subject", type=int, default=12)
    parser.add_argument("--calibration-mode", choices=["audio_only", "both"], default="audio_only")
    parser.add_argument("--split-mode", choices=["group", "random"], default="group")
    parser.add_argument("--group-col", default="session_id")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    manifest_calib = mark_calibration_samples(
        manifest=manifest,
        calm_label=args.calm_label,
        per_subject=args.calibration_per_subject,
        seed=args.seed,
    )
    manifest_calib_path = args.output_dir / "manifest_windowed_with_calibration.csv"
    manifest_calib.to_csv(manifest_calib_path, index=False)

    feat_df = extract_features(manifest_calib)
    audio_cols = [c for c in feat_df.columns if c.startswith("a_")]
    imu_cols = [c for c in feat_df.columns if c.startswith("i_")]

    if args.calibration_mode == "audio_only":
        # Only audio uses subject baseline delta; IMU stays absolute.
        merged = attach_delta_features(feat_df, audio_cols)
        audio_feat_cols = [f"{c}_delta" for c in audio_cols]
        imu_feat_cols = imu_cols
        fusion_feat_cols = audio_feat_cols + imu_feat_cols
    else:
        # Keep previous behavior: both audio and IMU use subject baseline delta.
        merged = attach_delta_features(feat_df, audio_cols + imu_cols)
        audio_feat_cols = [f"{c}_delta" for c in audio_cols]
        imu_feat_cols = [f"{c}_delta" for c in imu_cols]
        fusion_feat_cols = audio_feat_cols + imu_feat_cols

    r_audio = evaluate_split(
        merged,
        audio_feat_cols,
        split_mode=args.split_mode,
        group_col=args.group_col,
        seed=args.seed,
    )
    r_imu = evaluate_split(
        merged,
        imu_feat_cols,
        split_mode=args.split_mode,
        group_col=args.group_col,
        seed=args.seed,
    )
    r_fusion = evaluate_split(
        merged,
        fusion_feat_cols,
        split_mode=args.split_mode,
        group_col=args.group_col,
        seed=args.seed,
    )

    feat_path = args.output_dir / "multimodal_features_with_calibration.csv"
    merged.to_csv(feat_path, index=False)

    pred_audio = r_audio.pop("pred_df")
    pred_imu = r_imu.pop("pred_df")
    pred_fusion = r_fusion.pop("pred_df")
    pred_audio.to_csv(args.output_dir / "pred_audio_with_calibration.csv", index=False)
    pred_imu.to_csv(args.output_dir / "pred_imu_with_calibration.csv", index=False)
    pred_fusion.to_csv(args.output_dir / "pred_early_fusion_with_calibration.csv", index=False)

    calib_counts = (
        manifest_calib.groupby(["subject_id", "label"], as_index=False)["is_calibration"].sum().sort_values(["subject_id", "label"])
    )
    summary = {
        "manifest_path": str(args.manifest.resolve()),
        "manifest_with_calibration_path": str(manifest_calib_path.resolve()),
        "features_path": str(feat_path.resolve()),
        "n_samples_total": int(len(merged)),
        "n_calibration": int((merged["is_calibration"] == 1).sum()),
        "n_eval_samples": int((merged["is_calibration"] == 0).sum()),
        "model": "StandardScaler + LogisticRegression(max_iter=3000, class_weight='balanced')",
        "split": f"{args.split_mode} split on non-calibration samples (test_size=0.2, random_state=42, group_col={args.group_col})",
        "calibration_mode": args.calibration_mode,
        "calibration_per_subject_target": int(args.calibration_per_subject),
        "calibration_counts_by_subject_label": calib_counts.to_dict(orient="records"),
        "results": {
            "audio_with_calibration": r_audio,
            "imu_with_calibration": r_imu,
            "early_fusion_with_calibration": r_fusion,
        },
    }
    summary_path = args.output_dir / "baseline_results_with_calibration.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
