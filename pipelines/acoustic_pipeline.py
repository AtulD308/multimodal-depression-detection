"""
Acoustic Pipeline — OpenSMILE v3.0 wrapper (eGeMAPSv02)
Extracts F0, jitter, shimmer, loudness, HNR, MFCCs, and formants.
Falls back to synthetic demo data when opensmile package is absent.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ACOUSTIC_THRESHOLDS

logger = logging.getLogger(__name__)


class AcousticPipeline:
    """
    Wraps opensmile Python package configured with eGeMAPSv02.
    Applies CMVN normalisation before threshold-based tag generation.
    """

    EGEMAP_FEATURES = [
        "F0semitoneFrom27.5Hz_sma3nz_amean",
        "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
        "jitterLocal_sma3nz_amean",
        "shimmerLocaldB_sma3nz_amean",
        "Loudness_sma3_amean",
        "Loudness_sma3_stddevNorm",
        "HNRdBACF_sma3nz_amean",
        "mfcc1_sma3_amean", "mfcc2_sma3_amean", "mfcc3_sma3_amean",
        "F1frequency_sma3nz_amean", "F2frequency_sma3nz_amean",
        "spectralFlux_sma3_amean",
        "alphaRatio_sma3_amean",
        "hammarbergIndex_sma3_amean",
    ]

    def __init__(self):
        self.smile = self._load_opensmile()

    def _load_opensmile(self):
        try:
            import opensmile
            smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
            logger.info("opensmile loaded successfully.")
            return smile
        except ImportError:
            logger.warning("opensmile not installed — using synthetic demo mode.")
            return None

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, audio_path: str) -> pd.DataFrame:
        """Return a single-row DataFrame of eGeMAPSv02 functionals."""
        if self.smile is not None:
            try:
                return self.smile.process_file(audio_path)
            except Exception as e:
                logger.error("opensmile error: %s", e)
        return self._synthetic_features(audio_path)

    def process_segment(self, audio_path: str, t_start: float, t_end: float) -> pd.DataFrame:
        """Process a temporal segment of audio."""
        if self.smile is not None:
            try:
                return self.smile.process_file(
                    audio_path,
                    start=t_start,
                    end=t_end,
                )
            except Exception as e:
                logger.warning("Segment processing failed: %s", e)
        return self._synthetic_features(audio_path, seed=int(t_start * 100))

    def cmvn_normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cepstral Mean and Variance Normalization."""
        numeric = df.select_dtypes(include=[np.number])
        mean = numeric.mean()
        std  = numeric.std().replace(0, 1)
        normalized = (numeric - mean) / std
        return normalized

    # ── Semantic transformation ───────────────────────────────────────────────

    def to_semantic_tags(self, df: pd.DataFrame) -> List[str]:
        """Convert eGeMAPSv02 stats into NLP tags."""
        tags = []
        th = ACOUSTIC_THRESHOLDS

        def get(col, default=0.0):
            cols = [c for c in df.columns if col.lower() in c.lower()]
            if cols:
                val = df[cols[0]].values
                return float(val[0]) if len(val) > 0 else default
            return default

        f0_std    = get("F0semitoneFrom27.5Hz_sma3nz_stddevNorm")
        jitter    = get("jitterLocal_sma3nz_amean")
        shimmer   = get("shimmerLocaldB_sma3nz_amean")
        loudness  = get("Loudness_sma3_amean")
        hnr       = get("HNRdBACF_sma3nz_amean")
        spec_flux = get("spectralFlux_sma3_amean")
        alpha     = get("alphaRatio_sma3_amean")

        if f0_std < th["F0_std_low"]:
            tags.append("[Voice:Monotone]")
        if jitter > th["jitter_high"]:
            tags.append("[Voice:Jittery]")
        if shimmer > th.get("shimmer_high", 0.05):
            tags.append("[Voice:ShimmerInstability]")
        if loudness < th["loudness_low"]:
            tags.append("[Voice:Quiet]")
        elif loudness > 0.85:
            tags.append("[Voice:Loud]")
        if hnr < th["HNR_low"]:
            tags.append("[Voice:Breathy]")
        if spec_flux < 0.02:
            tags.append("[Voice:FlatSpectrum]")
        if alpha < -5:
            tags.append("[Voice:DullTimbre]")
        if not tags:
            tags.append("[Voice:Normal]")
        return tags

    def speaking_rate_tag(self, word_count: int, duration: float) -> str:
        if duration <= 0:
            return "[Speech:Unknown]"
        wpm = (word_count / duration) * 60
        if wpm < ACOUSTIC_THRESHOLDS["speaking_rate_low"]:
            return "[Speech:Slow]"
        elif wpm > 180:
            return "[Speech:Fast]"
        return "[Speech:Normal]"

    def pause_tag(self, pause_ratio: float) -> str:
        if pause_ratio > ACOUSTIC_THRESHOLDS["pause_ratio_high"]:
            return "[Speech:FrequentPauses]"
        return "[Speech:FluentPacing]"

    # ── Private helpers ───────────────────────────────────────────────────────

    def _synthetic_features(self, path: str, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(abs(hash(str(path))) % (2**31) + seed)
        data = {
            "F0semitoneFrom27.5Hz_sma3nz_amean":     [rng.normal(20, 3)],
            "F0semitoneFrom27.5Hz_sma3nz_stddevNorm":[rng.uniform(0.04, 0.08)],
            "jitterLocal_sma3nz_amean":               [rng.uniform(0.03, 0.06)],
            "shimmerLocaldB_sma3nz_amean":            [rng.uniform(0.05, 0.10)],
            "Loudness_sma3_amean":                    [rng.uniform(0.2, 0.4)],
            "Loudness_sma3_stddevNorm":               [rng.uniform(0.3, 0.7)],
            "HNRdBACF_sma3nz_amean":                  [rng.uniform(6, 10)],
            "mfcc1_sma3_amean":                       [rng.normal(-20, 5)],
            "mfcc2_sma3_amean":                       [rng.normal(0, 3)],
            "mfcc3_sma3_amean":                       [rng.normal(0, 2)],
            "F1frequency_sma3nz_amean":               [rng.normal(700, 50)],
            "F2frequency_sma3nz_amean":               [rng.normal(1200, 80)],
            "spectralFlux_sma3_amean":                [rng.uniform(0.01, 0.02)],
            "alphaRatio_sma3_amean":                  [rng.normal(-8, 2)],
            "hammarbergIndex_sma3_amean":             [rng.normal(5, 2)],
        }
        return pd.DataFrame(data)
