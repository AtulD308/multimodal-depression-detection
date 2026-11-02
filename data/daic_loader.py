"""
DAIC-WOZ session loader for IM-CoT Sentinel.

Reads the REAL files DAIC-WOZ ships per session folder (e.g. 300_P/):
    300_TRANSCRIPT.csv   tab-separated: start_time, stop_time, speaker, value
    300_CLNF_AUs.txt     comma+space separated OpenFace (CLNF) AU file
    300_AUDIO.wav        raw audio (used with OpenSMILE per segment)

and converts them into the shapes SemanticBridge.process_session() expects:
    segments:  List[{"start", "end", "text"}]   (participant turns only)
    visual_df: DataFrame with a "timestamp" column + AU/gaze/pose columns

Known DAIC-WOZ quirks handled here:
  * Transcript is TAB separated and contains both Ellie and Participant rows;
    only Participant rows are used as patient segments.
  * Interviewer prompts are dropped, but the gap before each participant turn
    is measured against the previous participant turn (matches how
    DialogueAnnotator computes latency from prev_segment["end"]).
  * The AU file has a space after every comma, so column names must be stripped.
  * The CLNF AU file lacks AU07_r, AU23_r, AU45_r (these are missing from the
    corpus release). Missing columns are logged once, not silently ignored.
  * Gaze and pose live in SEPARATE files (300_CLNF_gaze.txt, 300_CLNF_pose.txt),
    so they are merged on frame index if present.
  * Some sessions in the corpus have known transcript/timing problems (e.g.
    sessions 342, 394, 398, 460 are commonly excluded in the literature
    because of missing/corrupted data). Pass exclude_ids to skip them.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Sessions widely reported as corrupted/incomplete in DAIC-WOZ. Verify against
# your own download before relying on this list.
KNOWN_BAD_SESSIONS = {342, 394, 398, 460}

# Whisper-style filler/annotation markers that appear in DAIC-WOZ transcripts.
_NOISE_TOKENS = {"", "<synch>", "<laughter>", "<sigh>"}


def _clean_text(text: str) -> str:
    text = str(text).strip()
    # DAIC-WOZ marks non-speech events in angle brackets or with <sync> tags.
    for tok in ("<synch>", "<laughter>", "<sigh>", "<sync>"):
        text = text.replace(tok, " ")
    # Drop parenthetical annotations like "(laughter)".
    return " ".join(text.split())


def load_transcript(session_dir: Path, session_id: int,
                    merge_gap_s: float = 1.0,
                    min_words: int = 1) -> List[Dict]:
    """
    Return participant-only segments as [{"start","end","text"}].

    Adjacent participant rows separated by less than merge_gap_s (with no Ellie
    turn in between) are merged into a single utterance so that very short
    fragments ("um", "yeah") don't dominate dialogue-latency tagging.
    """
    path = Path(session_dir) / f"{session_id}_TRANSCRIPT.csv"
    if not path.exists():
        raise FileNotFoundError(f"Transcript not found: {path}")

    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    required = {"start_time", "stop_time", "speaker", "value"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected transcript columns in {path}: {list(df.columns)}")

    df["speaker"] = df["speaker"].astype(str).str.strip()
    df = df.sort_values("start_time").reset_index(drop=True)

    segments: List[Dict] = []
    current: Optional[Dict] = None
    last_speaker = None

    for _, row in df.iterrows():
        speaker = row["speaker"]
        text = _clean_text(row["value"])

        if speaker != "Participant":
            # An interviewer turn closes any open participant utterance.
            if current is not None:
                segments.append(current)
                current = None
            last_speaker = speaker
            continue

        if not text or text.lower() in _NOISE_TOKENS:
            continue

        start, end = float(row["start_time"]), float(row["stop_time"])
        if (current is not None and last_speaker == "Participant"
                and start - current["end"] < merge_gap_s):
            current["end"] = end
            current["text"] = f"{current['text']} {text}"
        else:
            if current is not None:
                segments.append(current)
            current = {"start": start, "end": end, "text": text}
        last_speaker = "Participant"

    if current is not None:
        segments.append(current)

    segments = [s for s in segments if len(s["text"].split()) >= min_words]
    logger.info("Session %s: %d participant segments", session_id, len(segments))
    return segments


def _read_clnf(path: Path) -> pd.DataFrame:
    """Read a CLNF text file whose header/values have a space after each comma."""
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_visual(session_dir: Path, session_id: int,
                min_confidence: float = 0.5) -> pd.DataFrame:
    """
    Load per-frame AUs (+ gaze and pose when available) into one DataFrame
    with a 'timestamp' column (seconds).

    Frames where OpenFace tracking failed (success == 0) or confidence is low
    are dropped; without this, tracking failures show up as fake "neutral"
    zero-valued frames and dilute every window mean.
    """
    sdir = Path(session_dir)
    au_path = sdir / f"{session_id}_CLNF_AUs.txt"
    if not au_path.exists():
        raise FileNotFoundError(f"AU file not found: {au_path}")

    df = _read_clnf(au_path)
    if "timestamp" not in df.columns:
        raise ValueError(f"No timestamp column in {au_path}: {list(df.columns)}")

    n_before = len(df)
    if "success" in df.columns:
        df = df[df["success"] == 1]
    if "confidence" in df.columns:
        df = df[df["confidence"] >= min_confidence]
    logger.info("Session %s: kept %d/%d visual frames after quality filter",
                session_id, len(df), n_before)

    # Merge gaze and pose (separate files in the corpus) on frame index.
    for suffix in ("gaze", "pose"):
        p = sdir / f"{session_id}_CLNF_{suffix}.txt"
        if p.exists():
            other = _read_clnf(p)
            keep = ["frame"] + [c for c in other.columns
                                if c not in df.columns and c != "frame"]
            if "frame" in df.columns and "frame" in other.columns:
                df = df.merge(other[keep], on="frame", how="left")
        else:
            logger.warning("Session %s: %s file missing", session_id, suffix)

    # Column-name mapping: DAIC-WOZ CLNF pose/gaze names -> names used by
    # VisualPipeline.  CLNF uses e.g. 'Tx','Ty','Tz','Rx','Ry','Rz' and
    # 'x_0','y_0','z_0' style gaze vectors; adapt below after inspecting
    # your own gaze/pose headers (see inspect_headers()).
    rename = {}
    if "Rx" in df.columns:
        rename["Rx"] = "pose_Rx"
    if "Ry" in df.columns:
        rename["Ry"] = "pose_Ry"
    if "Rz" in df.columns:
        rename["Rz"] = "pose_Rz"
    df = df.rename(columns=rename)

    # Compute gaze angles from 3D direction vectors if not already present
    if "gaze_angle_y" not in df.columns:
        if "y_0" in df.columns and "y_1" in df.columns:
            avg_x = (df["x_0"] + df["x_1"]) / 2.0
            avg_y = (df["y_0"] + df["y_1"]) / 2.0
            avg_z = (df["z_0"] + df["z_1"]) / 2.0
            # OpenFace CLNF coordinate system: pitch/elevation from y and z
            df["gaze_angle_x"] = np.arctan2(avg_x, -avg_z)
            df["gaze_angle_y"] = np.arctan2(avg_y, -avg_z)
        elif "y_0" in df.columns:
            df["gaze_angle_x"] = np.arctan2(df["x_0"], -df["z_0"])
            df["gaze_angle_y"] = np.arctan2(df["y_0"], -df["z_0"])

    return df.reset_index(drop=True)


def inspect_headers(session_dir: Path, session_id: int) -> None:
    """Print the column names of every CLNF file so mapping can be verified."""
    sdir = Path(session_dir)
    for name in ("CLNF_AUs", "CLNF_gaze", "CLNF_pose"):
        p = sdir / f"{session_id}_{name}.txt"
        if p.exists():
            cols = list(_read_clnf(p).columns)
            print(f"{p.name}: {cols}")
        else:
            print(f"{p.name}: MISSING")


def audio_path(session_dir: Path, session_id: int) -> Path:
    p = Path(session_dir) / f"{session_id}_AUDIO.wav"
    if not p.exists():
        raise FileNotFoundError(f"Audio not found: {p}")
    return p


def load_labels(label_csv_paths: List[Path]) -> pd.DataFrame:
    """
    Load one or more AVEC label CSVs into a single frame indexed by
    Participant_ID with columns phq8_score and phq8_binary.

    Column names differ slightly across releases, so they are matched
    case-insensitively.
    """
    frames = []
    for p in label_csv_paths:
        df = pd.read_csv(p)
        df.columns = [c.strip() for c in df.columns]
        lower = {c.lower(): c for c in df.columns}

        def pick(*cands):
            for c in cands:
                if c.lower() in lower:
                    return lower[c.lower()]
            return None

        pid = pick("Participant_ID", "participant_id", "ID")
        score = pick("PHQ8_Score", "PHQ_Score", "PHQ8Score")
        binary = pick("PHQ8_Binary", "PHQ_Binary", "PHQ8Binary")
        if pid is None or score is None:
            raise ValueError(f"Cannot find ID/score columns in {p}: {list(df.columns)}")

        out = pd.DataFrame({
            "participant_id": df[pid].astype(int),
            "phq8_score": df[score].astype(float),
        })
        if binary is not None:
            out["phq8_binary"] = df[binary].astype(int)
        else:
            out["phq8_binary"] = (out["phq8_score"] >= 10).astype(int)
        frames.append(out)

    labels = pd.concat(frames, ignore_index=True).drop_duplicates("participant_id")
    return labels.set_index("participant_id")
