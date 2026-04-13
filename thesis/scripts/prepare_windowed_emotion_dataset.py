#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_LABELS = ("afraid", "angry", "calm", "happy", "sad", "surprised")


@dataclass
class Recording:
    label: str
    session_dir: Path
    session_id: str
    audio_path: Path
    imu_path: Path
    meta_path: Path


def read_wave(path: Path) -> tuple[np.ndarray, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.getnframes()
        raw = wf.readframes(frames)
    if sample_width != 2:
        raise ValueError(f"unsupported sample width={sample_width} for {path}")
    x = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        x = x.reshape(-1, channels)
    return x, sample_rate, channels, sample_width


def write_wave(path: Path, data: np.ndarray, sample_rate: int, channels: int, sample_width: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes(order="C"))


def load_recordings(root: Path, labels: Iterable[str]) -> list[Recording]:
    recs: list[Recording] = []
    for label in labels:
        label_dir = root / label
        if not label_dir.exists():
            continue
        for session_dir in sorted(p for p in label_dir.iterdir() if p.is_dir()):
            audio_path = session_dir / "audio.wav"
            imu_path = session_dir / "imu.csv"
            meta_path = session_dir / "meta.jsonl"
            if audio_path.exists() and imu_path.exists() and meta_path.exists():
                recs.append(
                    Recording(
                        label=label,
                        session_dir=session_dir,
                        session_id=session_dir.name,
                        audio_path=audio_path,
                        imu_path=imu_path,
                        meta_path=meta_path,
                    )
                )
    return recs


def build_windows(duration_sec: float, win_sec: float, hop_sec: float) -> list[tuple[float, float]]:
    if duration_sec < win_sec:
        return []
    n = int(math.floor((duration_sec - win_sec) / hop_sec)) + 1
    windows: list[tuple[float, float]] = []
    for i in range(n):
        s = i * hop_sec
        e = s + win_sec
        if e <= duration_sec + 1e-9:
            windows.append((s, e))
    return windows


def find_meta_bounds(meta_path: Path) -> tuple[int | None, int | None]:
    start_ts = None
    end_ts = None
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        evt = obj.get("event")
        if evt == "capture_started" and start_ts is None:
            start_ts = obj.get("timestamp_us")
        elif evt == "capture_stopped":
            end_ts = obj.get("timestamp_us")
    return start_ts, end_ts


def slice_imu(imu_df: pd.DataFrame, start_sec: float, end_sec: float) -> pd.DataFrame:
    if imu_df.empty:
        return imu_df.copy()
    t0 = float(imu_df["timestamp_us"].iloc[0])
    t_sec = (imu_df["timestamp_us"] - t0) / 1e6
    return imu_df[(t_sec >= start_sec) & (t_sec < end_sec)].copy()


def slice_audio(audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    s = int(round(start_sec * sr))
    e = int(round(end_sec * sr))
    return audio[s:e].copy()


def ensure_min_windows(
    duration_sec: float,
    base_win_sec: float,
    base_hop_sec: float,
    min_count: int,
    secondary_hop_sec: float,
) -> list[tuple[float, float]]:
    base = build_windows(duration_sec, base_win_sec, base_hop_sec)
    if len(base) >= min_count:
        return base
    dense = build_windows(duration_sec, base_win_sec, secondary_hop_sec)
    if len(dense) >= min_count:
        return dense[:min_count]
    return dense


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("/Users/shiluxin/Desktop/AIOT/project/xiaozhi-esp32/captures/20260403_172041/0403"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/Users/shiluxin/Desktop/AIOT/project/proposal/thesis/data/windowed_20260403_0403"),
    )
    parser.add_argument("--labels", nargs="*", default=list(DEFAULT_LABELS))
    parser.add_argument("--window-sec", type=float, default=6.0)
    parser.add_argument("--hop-sec", type=float, default=3.0)
    parser.add_argument("--min-per-label", type=int, default=30)
    parser.add_argument("--secondary-hop-sec", type=float, default=1.5)
    parser.add_argument("--subject-id", default="S0403")
    parser.add_argument("--scene", default="read_long_text")
    parser.add_argument("--device", default="bread-compact-wifi-mpu6050")
    args = parser.parse_args()

    recordings = load_recordings(args.input_root, args.labels)
    if not recordings:
        raise SystemExit(f"no recordings found under {args.input_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    samples_root = args.output_root / "samples"
    samples_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    label_counter: dict[str, int] = {label: 0 for label in args.labels}

    for rec in recordings:
        audio, sr, channels, sample_width = read_wave(rec.audio_path)
        duration_sec = audio.shape[0] / float(sr)
        imu_df = pd.read_csv(rec.imu_path)
        windows = ensure_min_windows(
            duration_sec=duration_sec,
            base_win_sec=args.window_sec,
            base_hop_sec=args.hop_sec,
            min_count=args.min_per_label,
            secondary_hop_sec=args.secondary_hop_sec,
        )

        if not windows:
            print(f"[WARN] no valid windows for {rec.label}/{rec.session_id}, duration={duration_sec:.3f}s")
            continue

        if len(windows) < args.min_per_label:
            print(
                f"[WARN] {rec.label} only {len(windows)} windows available (<{args.min_per_label}), "
                f"duration={duration_sec:.3f}s"
            )

        start_ts_us, end_ts_us = find_meta_bounds(rec.meta_path)
        max_keep = max(args.min_per_label, len(windows))
        for idx, (start_sec, end_sec) in enumerate(windows[:max_keep]):
            sample_name = f"{rec.label}_{rec.session_id}_w{idx:03d}"
            out_dir = samples_root / rec.label / sample_name
            out_dir.mkdir(parents=True, exist_ok=True)

            seg_audio = slice_audio(audio, sr, start_sec, end_sec)
            seg_imu = slice_imu(imu_df, start_sec, end_sec)
            if seg_audio.shape[0] <= 0 or seg_imu.empty:
                continue

            out_audio = out_dir / "audio.wav"
            out_imu = out_dir / "imu.csv"
            out_meta = out_dir / "meta.json"

            write_wave(out_audio, seg_audio, sr, channels, sample_width)
            seg_imu.to_csv(out_imu, index=False)
            out_meta.write_text(
                json.dumps(
                    {
                        "source_meta_path": str(rec.meta_path.resolve()),
                        "source_session_id": rec.session_id,
                        "label": rec.label,
                        "window_index": idx,
                        "window_start_sec": start_sec,
                        "window_end_sec": end_sec,
                        "window_len_sec": args.window_sec,
                        "hop_sec": args.hop_sec,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            rows.append(
                {
                    "sample_id": sample_name,
                    "subject_id": args.subject_id,
                    "session_group": args.input_root.name,
                    "session_id": rec.session_id,
                    "audio_path": str(out_audio.resolve()),
                    "imu_path": str(out_imu.resolve()),
                    "meta_path": str(out_meta.resolve()),
                    "label": rec.label,
                    "is_calibration": 0,
                    "scene": args.scene,
                    "device": args.device,
                    "notes": f"window_{idx}",
                    "start_ts_us": start_ts_us,
                    "end_ts_us": end_ts_us,
                    "window_start_sec": start_sec,
                    "window_end_sec": end_sec,
                    "window_len_sec": args.window_sec,
                    "source_audio_path": str(rec.audio_path.resolve()),
                    "source_imu_path": str(rec.imu_path.resolve()),
                }
            )
            label_counter[rec.label] = label_counter.get(rec.label, 0) + 1

    manifest = pd.DataFrame(rows).sort_values(["label", "session_id", "window_start_sec"]).reset_index(drop=True)
    manifest_path = args.output_root / "manifest_windowed.csv"
    manifest.to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)

    summary = {
        "input_root": str(args.input_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "min_per_label": args.min_per_label,
        "secondary_hop_sec": args.secondary_hop_sec,
        "n_samples": int(len(manifest)),
        "by_label": {k: int(v) for k, v in sorted(label_counter.items())},
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
