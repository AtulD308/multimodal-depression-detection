"""
IM-CoT Sentinel — Live Terminal Clinical Diagnostic CLI
Demonstrates real-time multimodal data ingestion, feature extraction,
semantic bridging, and clinical Chain-of-Thought reasoning from the command line.

Usage:
    python cli_diagnose.py --session 300
    python cli_diagnose.py --session 302
    python cli_diagnose.py --session 305
"""

import argparse
import sys
import time
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Safe UTF-8 console output for Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

from data.daic_loader import load_transcript, load_visual, load_labels
from pipelines.visual_pipeline import VisualPipeline
from pipelines.acoustic_pipeline import AcousticPipeline
from semantic_bridge.bridge import SemanticBridge
from model.inference import InferenceEngine, build_prompt
from evaluation.metrics import rationale_quality
from config import SYSTEM_PROMPT


def print_banner():
    banner = """
================================================================================
   IM-CoT SENTINEL : LIVE MULTIMODAL CLINICAL DIAGNOSTIC CLI
   Interpretable Chain-of-Thought Framework for Depression Screening
================================================================================
"""
    print(banner)


def find_session_folder(session_id: int):
    search_dirs = [
        Path(r"C:\Users\anujd\Downloads"),
        Path(__file__).parent / "data",
    ]
    for root in search_dirs:
        if not root.exists():
            continue
        direct = root / f"{session_id}_P"
        if direct.exists() and (direct / f"{session_id}_TRANSCRIPT.csv").exists():
            return direct
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith(f"{session_id}_") and (d / f"{session_id}_TRANSCRIPT.csv").exists():
                return d
    return None


def get_ground_truth(session_id: int):
    label_files = [
        Path(r"C:\Users\anujd\Downloads\train_split_Depression_AVEC2017.csv"),
        Path(r"C:\Users\anujd\Downloads\dev_split_Depression_AVEC2017.csv"),
        Path(__file__).parent / "data" / "train_split_Depression_AVEC2017.csv",
        Path(__file__).parent / "data" / "dev_split_Depression_AVEC2017.csv",
    ]
    existing = [p for p in label_files if p.exists()]
    if not existing:
        return None, None
    try:
        labels = load_labels(existing)
        if session_id in labels.index:
            score = int(labels.loc[session_id, "phq8_score"])
            binary = int(labels.loc[session_id, "phq8_binary"])
            diag = "Depressed" if binary == 1 else "Non-Depressed"
            return score, diag
    except Exception:
        pass
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Run live multimodal screening on a DAIC session.")
    parser.add_argument("--session", type=int, default=300, help="Session ID (e.g. 300, 301, 302, 305)")
    args = parser.parse_args()

    session_id = args.session
    print_banner()
    print(f"[*] Target Participant: Session {session_id}")

    sdir = find_session_folder(session_id)
    if not sdir:
        print(f"[!] Error: Session {session_id} not found in Downloads or data directory.")
        sys.exit(1)

    print(f"[*] Found session directory: {sdir}")
    print("\n" + "-" * 80)
    print("  STAGE 1: RAW MULTIMODAL INGESTION & QUALITY FILTERING")
    print("-" * 80)
    time.sleep(0.3)

    trans_path = sdir / f"{session_id}_TRANSCRIPT.csv"
    raw_trans = pd.read_csv(trans_path, sep="\t")
    raw_trans.columns = [c.strip() for c in raw_trans.columns]
    n_total_rows = len(raw_trans)
    n_part_turns = int((raw_trans["speaker"].astype(str).str.lower() == "participant").sum())
    n_ellie_turns = n_total_rows - n_part_turns

    print(f"  [+] Ingested transcript: {trans_path.name}")
    print(f"      - Total transcript turns: {n_total_rows}")
    print(f"      - Participant speaking turns: {n_part_turns}")
    print(f"      - Ellie (Interviewer) excluded prompts: {n_ellie_turns}")

    au_path = sdir / f"{session_id}_CLNF_AUs.txt"
    if au_path.exists():
        with open(au_path, "r", encoding="utf-8", errors="ignore") as f:
            n_raw_frames = max(sum(1 for _ in f) - 1, 0)
        print(f"  [+] Ingested OpenFace Action Units: {au_path.name}")
        print(f"      - Raw 30 FPS video frames recorded: {n_raw_frames:,}")

    segments = load_transcript(sdir, session_id)
    visual_df = load_visual(sdir, session_id)
    n_kept_frames = len(visual_df)
    retention_rate = (n_kept_frames / max(n_raw_frames, 1)) * 100

    print(f"  [+] Applied OpenFace Quality Filter (confidence >= 0.5, success == 1):")
    print(f"      - Retained frames: {n_kept_frames:,} ({retention_rate:.1f}% tracking quality)")
    print(f"      - Discarded occluded/low-confidence frames: {n_raw_frames - n_kept_frames:,}")

    print("\n" + "-" * 80)
    print("  STAGE 2: TEMPORAL WINDOWING & SPEAKER ALIGNMENT")
    print("-" * 80)
    time.sleep(0.3)

    vp = VisualPipeline()
    ap = AcousticPipeline()
    bridge = SemanticBridge()

    sample_count = min(3, len(segments))
    print(f"  [+] Slicing continuous video/audio streams into {len(segments)} participant turns.")
    print(f"  [+] Sample window alignment trace:")
    for idx in range(sample_count):
        seg = segments[idx]
        t_s = float(seg["start"])
        t_e = float(seg["end"])
        f_slice = visual_df[(visual_df["timestamp"] >= t_s) & (visual_df["timestamp"] <= t_e)]
        stats = vp.extract_window(visual_df, t_s, t_e)
        au04 = float(stats.get("AU04_r_mean", 0.0))
        au12 = float(stats.get("AU12_r_mean", 0.0))
        gaze_y = float(stats.get("gaze_angle_y_mean", 0.0))
        pitch = float(stats.get("pose_Rx_mean", 0.0))
        print(f"      Turn {idx+1} [{t_s:.2f}s - {t_e:.2f}s | {t_e-t_s:.2f}s]: \"{seg['text']}\"")
        print(f"        -> Frames: {len(f_slice)} | AU04(Frown): {au04:.3f} | AU12(Smile): {au12:.3f} | Gaze Pitch: {gaze_y:.3f} rad")

    print("\n" + "-" * 80)
    print("  STAGE 3: THE 5-MODULE SEMANTIC BRIDGE (CONTINUOUS-TO-SYMBOLIC)")
    print("-" * 80)
    time.sleep(0.3)

    aug_text, records = bridge.process_session(segments, visual_df, None, vp, ap)
    all_emitted_tags = []
    for r in records:
        all_emitted_tags.extend(r.get("all_tags", []))
    from collections import Counter
    top_tags = Counter(all_emitted_tags).most_common(8)

    print("  [+] Converted continuous bio-signals to discrete natural language tokens.")
    print("  [+] Top extracted clinical biomarker tokens across interview:")
    for tag, cnt in top_tags:
        print(f"      - {tag:<35} : {cnt:>3} occurrences")

    print("\n" + "-" * 80)
    print("  STAGE 4: MULTIMODAL PROMPT SERIALIZATION (LLAMA-3 INSTRUCTION FORMAT)")
    print("-" * 80)
    time.sleep(0.3)

    full_prompt = build_prompt(aug_text)
    print(f"  [+] Serialized augmented conversational transcript with Meta-Llama-3 special tokens.")
    print(f"  [+] Total Prompt Length: {len(full_prompt):,} characters (~{len(full_prompt)//4:,} tokens)")
    print("  [+] In-Context Prompt Snippet:")
    sample_lines = aug_text.strip().split("\n\n")[:2]
    for sl in sample_lines:
        for line in sl.split("\n"):
            print(f"      | {line}")

    print("\n" + "-" * 80)
    print("  STAGE 5: CHAIN-OF-THOUGHT (CoT) CLINICAL REASONING")
    print("-" * 80)
    time.sleep(0.4)

    engine = InferenceEngine()
    result = engine.predict(aug_text, records)
    quality = rationale_quality(result["rationale"], records)

    print("  [+] Generated DSM-5 grounded clinical Chain-of-Thought reasoning:")
    print()
    for line in result.get("rationale", "").split("\n"):
        print(f"      {line}")

    print("\n" + "-" * 80)
    print("  STAGE 6: CLINICAL SCORING & GROUND TRUTH VALIDATION")
    print("-" * 80)
    time.sleep(0.3)

    pred_phq8 = int(result.get("phq8_score", 0))
    pred_diag = result.get("diagnosis", "Non-Depressed")
    pred_sev = result.get("severity", "").replace("_", " ").upper()
    gt_score, gt_diag = get_ground_truth(session_id)

    print(f"  [+] Predicted PHQ-8 Severity Score : {pred_phq8} / 24 ({pred_sev})")
    print(f"  [+] Predicted Clinical Diagnosis   : {pred_diag}")
    if gt_score is not None:
        diff = abs(pred_phq8 - gt_score)
        match = (pred_diag == gt_diag)
        status_str = "MATCH (CORRECT) [OK]" if match else "MISMATCH"
        print(f"  [+] Official AVEC Ground Truth     : {gt_score} / 24 ({gt_diag})")
        print(f"  [+] Diagnosis Classification Match : {status_str}")
        print(f"  [+] Severity Error Deviation (MAE) : Δ {diff} points")
    else:
        print(f"  [+] Official AVEC Ground Truth     : Test split (Held out)")

    g_score = quality.get("grounding_score", 1.0)
    print(f"  [+] Hallucination Grounding Score  : {g_score * 100:.1f}% Verified")
    print("================================================================================")
    print("  DIAGNOSTIC PIPELINE EXECUTION COMPLETE")
    print("================================================================================\n")


if __name__ == "__main__":
    main()
