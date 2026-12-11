"""Approximate onset analysis for isolated notes. Not a pitch or technique evaluator."""
import argparse
import json
import librosa
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio")
    p.add_argument("--bpm", type=float, default=None)
    p.add_argument("--notes-per-beat", type=float, default=1)
    args = p.parse_args()
    if (args.bpm is not None and args.bpm <= 0) or args.notes_per_beat <= 0:
        p.error("BPM and notes per beat must be positive")
    y, sr = librosa.load(args.audio, sr=None, mono=True)
    if not len(y) or not np.any(y):
        p.error("Empty or silent recording")
    hop = 128
    times = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="time")
    intervals = np.diff(times) * 1000
    rms = []
    for t in times:
        start = int(t * sr)
        segment = y[start:start + int(sr * .08)]
        rms.append(float(np.sqrt(np.mean(segment ** 2))) if len(segment) else 0.0)
    peak = max(rms, default=0.0)
    report = {"onsets_sec": times.round(3).tolist(), "intervals_ms": intervals.round(1).tolist(),
              "median_interval_ms": float(np.median(intervals)) if len(intervals) else None,
              "relative_attack_window_rms": [round(x / peak, 3) if peak else 0 for x in rms],
              "warning": "Approximate onsets only; false/missed detections possible. Not MIDI velocity."}
    if args.bpm:
        target = 60000 / (args.bpm * args.notes_per_beat)
        report["target_interval_ms"] = target
        report["interval_deviation_ms"] = (intervals - target).round(1).tolist()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
