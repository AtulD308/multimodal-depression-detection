"""
Threshold calibration for IM-CoT Sentinel.

The thresholds in config.py (AU04_frown=2.0, AU12_smile_low=0.5, ...) were
written before any real DAIC-WOZ data had been processed. This script
measures the ACTUAL distribution of each visual feature, per transcript
segment, on real sessions, and reports percentiles plus how differently
depressed vs non-depressed participants score, so thresholds can be chosen
from data.

Run on the TRAINING split only. Choosing thresholds on the same sessions you
later report results on leaks information and inflates your numbers.

Usage:
    python calibrate_thresholds.py --data_dir "C:\\Users\\anujd\\Downloads" ^
        --labels "C:\\Users\\anujd\\Downloads\\train_split_Depression_AVEC2017.csv"
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data.daic_loader import (KNOWN_BAD_SESSIONS, load_labels, load_transcript,
                              load_visual)
from pipelines import VisualPipeline

FEATURES = ["AU04_r", "AU12_r", "AU15_r", "AU06_r", "AU01_r",
            "gaze_angle_y", "pose_Rx"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    labels = load_labels([Path(p) for p in args.labels])
    vp = VisualPipeline()

    rows = []
    for d in sorted(Path(args.data_dir).iterdir()):
        m = re.fullmatch(r"(\d+)_P", d.name)
        if not (m and d.is_dir()):
            continue
        sid = int(m.group(1))
        if sid in KNOWN_BAD_SESSIONS or sid not in labels.index:
            continue
        try:
            segs = load_transcript(d, sid)
            vdf = load_visual(d, sid)
        except Exception as e:
            print(f"skip {sid}: {e}")
            continue
        for s in segs:
            stats = vp.extract_window(vdf, s["start"], s["end"])
            rec = {"session": sid, "binary": int(labels.loc[sid, "phq8_binary"])}
            for f in FEATURES:
                rec[f] = stats.get(f"{f}_mean", np.nan)
            rows.append(rec)
        if args.limit and len({r["session"] for r in rows}) >= args.limit:
            break

    if not rows:
        sys.exit("No segments collected. Check --data_dir and --labels.")

    df = pd.DataFrame(rows)
    n_sess = df["session"].nunique()
    n_pos = df.groupby("session")["binary"].first().sum()
    print(f"\nSegments: {len(df)}   Sessions: {n_sess}   Depressed sessions: {int(n_pos)}")
    if n_sess < 20 or n_pos < 5:
        print("WARNING: very few sessions/positives. Percentiles are indicative "
              "only; do not treat any separation below as evidence.\n")

    print("\nPer-segment feature percentiles (all segments):")
    print(df[FEATURES].describe(percentiles=[.1, .25, .5, .75, .9]).round(3).T
          [["10%", "25%", "50%", "75%", "90%"]])

    # Session-level means, then compare groups. Session is the unit of analysis:
    # segments from one person are not independent samples.
    sess = df.groupby("session").agg({**{f: "mean" for f in FEATURES}, "binary": "first"})
    print("\nSession-level means by group (depressed=1):")
    print(sess.groupby("binary")[FEATURES].mean().round(3).T)

    print("\nEffect size per feature (Cohen's d, session level; |d|>0.5 is "
          "moderate, >0.8 large; sign = depressed minus non-depressed):")
    g1, g0 = sess[sess.binary == 1], sess[sess.binary == 0]
    for f in FEATURES:
        if len(g1) > 1 and len(g0) > 1:
            pooled = np.sqrt(((len(g1)-1)*g1[f].var() + (len(g0)-1)*g0[f].var())
                             / (len(g1) + len(g0) - 2))
            d = (g1[f].mean() - g0[f].mean()) / pooled if pooled > 0 else np.nan
            print(f"  {f:14s} d = {d:+.2f}")
    print("\nHow to use this: pick a threshold near the percentile where the "
          "feature actually separates the groups, and drop tags whose effect "
          "size is near zero instead of letting them add score.")


if __name__ == "__main__":
    main()
