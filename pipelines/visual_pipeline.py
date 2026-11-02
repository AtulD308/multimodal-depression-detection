"""
Visual Pipeline — OpenFace 2.0 wrapper
Extracts Action Units, gaze, and head pose per video frame.
Falls back to synthetic demo data when OpenFace binary is absent.
"""

import subprocess
import tempfile
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import sys
import os
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VISUAL_THRESHOLDS

logger = logging.getLogger(__name__)


class VisualPipeline:
    """
    Wraps OpenFace 2.0 FeatureExtraction binary.
    Produces per-frame AU intensities, gaze vectors, and head pose angles.
    """

    AU_COLUMNS = [
        "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r",
        "AU07_r", "AU09_r", "AU10_r", "AU12_r", "AU14_r",
        "AU15_r", "AU17_r", "AU20_r", "AU23_r", "AU25_r",
        "AU26_r", "AU45_r"
    ]
    GAZE_COLUMNS = ["gaze_angle_x", "gaze_angle_y"]
    POSE_COLUMNS = ["pose_Rx", "pose_Ry", "pose_Rz"]

    def __init__(self, openface_bin: Optional[str] = None):
        self.openface_bin = openface_bin or self._find_openface()
        self.available = self.openface_bin is not None
        if not self.available:
            logger.warning("OpenFace binary not found — using synthetic demo mode.")

    def _find_openface(self) -> Optional[str]:
        candidates = [
            "/usr/local/bin/FeatureExtraction",
            "/opt/openface/build/bin/FeatureExtraction",
            "FeatureExtraction",
        ]
        for c in candidates:
            if Path(c).exists():
                return c
        return None

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, video_path: str) -> pd.DataFrame:
        """Return a DataFrame indexed by timestamp (seconds)."""
        if self.available:
            return self._run_openface(video_path)
        return self._synthetic_features(video_path)

    def extract_window(self, df: pd.DataFrame, t_start: float, t_end: float) -> Dict:
        """Aggregate features over a temporal window."""
        mask = (df["timestamp"] >= t_start) & (df["timestamp"] < t_end)
        chunk = df[mask]
        if chunk.empty:
            return self._empty_stats()
        stats = {}
        for col in self.AU_COLUMNS + self.GAZE_COLUMNS + self.POSE_COLUMNS:
            if col in chunk.columns:
                stats[f"{col}_mean"] = float(chunk[col].mean())
                stats[f"{col}_std"]  = float(chunk[col].std(ddof=0))
                stats[f"{col}_max"]  = float(chunk[col].max())
        return stats

    # ── Semantic transformation ───────────────────────────────────────────────

    def to_semantic_tags(self, stats: Dict) -> List[str]:
        """Convert numeric window stats into NLP-readable tags."""
        tags = []
        th = VISUAL_THRESHOLDS

        def m(col): return stats.get(f"{col}_mean", 0.0)

        if m("AU04_r") > th["AU04_frown"]:
            tags.append("[Facial:Frowning]")
        if m("AU12_r") < th["AU12_smile_low"]:
            tags.append("[Facial:ReducedSmile]")
        if m("AU15_r") > th["AU15_lip_dep"]:
            tags.append("[Facial:LipCornerDepression]")
        if m("AU01_r") > th["AU01_inner_brow"]:
            tags.append("[Facial:InnerBrowRaise]")
        if m("gaze_angle_y") < th["gaze_down"]:
            tags.append("[Gaze:Downward]")
        if m("pose_Rx") < th["head_pitch_down"]:
            tags.append("[Head:TiltedDown]")
        if m("AU06_r") < 0.15 and m("AU12_r") < 0.05 and m("AU04_r") < 0.3 and stats.get("AU12_r_std", 0.0) < 0.04:
            tags.append("[Facial:BluntedAffect]")
        if m("AU45_r") > th.get("blink_rate_high", 30) / 30:
            tags.append("[Facial:FrequentBlinking]")
        if not tags or (len(tags) == 1 and tags[0] == "[Facial:ReducedSmile]"):
            tags.append("[Facial:Neutral]")
        return tags

    # ── Private helpers ───────────────────────────────────────────────────────

    def _run_openface(self, video_path: str) -> pd.DataFrame:
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                self.openface_bin,
                "-f", video_path,
                "-out_dir", tmp,
                "-aus", "-gaze", "-pose",
                "-2Dfp", "-3Dfp",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                logger.error("OpenFace error: %s", result.stderr)
                return self._synthetic_features(video_path)
            csv_files = list(Path(tmp).glob("*.csv"))
            if not csv_files:
                return self._synthetic_features(video_path)
            df = pd.read_csv(csv_files[0])
            df.columns = [c.strip() for c in df.columns]
            if "timestamp" not in df.columns and " timestamp" in df.columns:
                df.rename(columns={" timestamp": "timestamp"}, inplace=True)
            return df

    def _synthetic_features(self, video_path: str, n_frames: int = 900) -> pd.DataFrame:
        """
        Generate NEUTRAL synthetic AU data for demo / testing when OpenFace
        is unavailable.

        IMPORTANT: this must NOT encode any depression signature. Earlier
        versions hardcoded elevated AU04 / low AU12 ("simulate mild
        depression") into every session regardless of content, which meant
        every video-derived session was tagged [Facial:Frowning],
        [Facial:ReducedSmile], [Gaze:Downward], etc. unconditionally --
        biasing the whole system toward "Depressed" whenever OpenFace
        wasn't installed, independent of what the person actually said.
        Values below sit inside VISUAL_THRESHOLDS' non-triggering range
        (see config.py) so that in a synthetic/demo run, the discriminative
        signal comes from the text-derived tags (Emotion/Sentiment/Cognitive/
        Dialogue), not from a fabricated facial signature. This is still not
        a substitute for running real OpenFace on real video.
        """
        rng = np.random.default_rng(abs(hash(str(video_path))) % (2**31))
        t = np.linspace(0, 30, n_frames)
        data = {"timestamp": t}

        # Neutral baseline: mild, low-amplitude activity across all AUs,
        # centered well below the thresholds that trigger a semantic tag.
        for col in self.AU_COLUMNS:
            if col == "AU12_r":
                # Keep smiling AU comfortably above the "reduced smile" floor.
                data[col] = np.clip(rng.normal(1.0, 0.4, n_frames), 0, 5)
            elif col == "AU06_r":
                data[col] = np.clip(rng.normal(1.0, 0.4, n_frames), 0, 5)
            else:
                # AU04, AU15, and the rest: low, neutral background activity.
                data[col] = np.clip(rng.exponential(0.4, n_frames), 0, 5)

        data["gaze_angle_x"] = rng.normal(0.0, 0.1, n_frames)
        data["gaze_angle_y"] = rng.normal(0.0, 0.1, n_frames)   # centered, not downward-biased
        data["pose_Rx"] = rng.normal(0.0, 0.05, n_frames)       # centered, not tilted-down-biased
        data["pose_Ry"] = rng.normal(0.0,  0.08, n_frames)
        data["pose_Rz"] = rng.normal(0.0,  0.04, n_frames)
        return pd.DataFrame(data)

    def _empty_stats(self) -> Dict:
        stats = {}
        for col in self.AU_COLUMNS + self.GAZE_COLUMNS + self.POSE_COLUMNS:
            for s in ["mean", "std", "max"]:
                stats[f"{col}_{s}"] = 0.0
        return stats
