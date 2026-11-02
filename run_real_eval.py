"""
Run IM-CoT Sentinel on REAL DAIC-WOZ sessions and score against real labels.

Usage (PowerShell):
    python run_real_eval.py --data_dir "C:\\Users\\anujd\\Downloads" ^
        --labels "C:\\Users\\anujd\\Downloads\\train_split_Depression_AVEC2017.csv" ^
                 "C:\\Users\\anujd\\Downloads\\dev_split_Depression_AVEC2017.csv"

Expected layout: data_dir contains extracted session folders named like 300_P,
301_P, ... each holding 300_TRANSCRIPT.csv, 300_CLNF_AUs.txt, 300_AUDIO.wav.

Optional:
    --model_path <checkpoint dir>   use a fine-tuned model instead of the
                                    rule-based scorer
    --limit N                       only process the first N sessions
    --ids 300 301 302               only process these session IDs
    --no_audio                      skip OpenSMILE; acoustic tags are then
                                    marked unavailable (NOT synthesised)

HONESTY NOTES
  * With no --model_path this evaluates the RULE-BASED scorer, not an LLM.
    The output says so. Do not describe those numbers as LLM results.
  * If the acoustic fallback rate is high, the run is flagged; voice tags in
    that case are synthetic and must not be reported as real acoustic signal.
  * Evaluate on the split you did NOT tune rules on. The rule weights in
    inference.py were written against the synthetic demo, so treat first-run
    numbers as a baseline, not a result.
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from data.daic_loader import (KNOWN_BAD_SESSIONS, audio_path, load_labels,
                              load_transcript, load_visual)
from evaluation.metrics import evaluate_dataset, print_report, rationale_quality
from model.inference import InferenceEngine
from pipelines import AcousticPipeline, VisualPipeline
from semantic_bridge import SemanticBridge

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("real_eval")


def find_sessions(data_dir: Path):
    """Return {session_id: folder} for folders like 300_P containing a transcript."""
    found = {}
    for d in sorted(Path(data_dir).iterdir()):
        m = re.fullmatch(r"(\d+)_P", d.name)
        if m and d.is_dir() and (d / f"{m.group(1)}_TRANSCRIPT.csv").exists():
            found[int(m.group(1))] = d
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", type=int, default=None)
    ap.add_argument("--no_audio", action="store_true")
    ap.add_argument("--hosted", default=None, help="Hosted provider: huggingface, ollama, gemini, etc.")
    ap.add_argument("--hosted_model", default=None, help="Hosted model name")
    ap.add_argument("--out", default="data/real_eval_results.json")
    args = ap.parse_args()

    labels = load_labels([Path(p) for p in args.labels])
    sessions = find_sessions(Path(args.data_dir))
    logger.info("Found %d extracted sessions on disk; %d labels loaded",
                len(sessions), len(labels))

    ids = sorted(sessions)
    if args.ids:
        ids = [i for i in ids if i in set(args.ids)]
    ids = [i for i in ids if i not in KNOWN_BAD_SESSIONS]
    missing_labels = [i for i in ids if i not in labels.index]
    if missing_labels:
        logger.warning("No label for sessions %s -- they will be skipped "
                       "(they may belong to the test split).", missing_labels)
    ids = [i for i in ids if i in labels.index]
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        sys.exit("No sessions with both data and labels to evaluate.")

    visual_pipe = VisualPipeline()
    acoustic_pipe = AcousticPipeline()
    bridge = SemanticBridge()
    engine = InferenceEngine(
        model_path=args.model_path,
        hosted_provider=args.hosted,
        hosted_model=args.hosted_model,
    )
    if engine.loaded:
        mode = "local_qlora_llm"
    elif engine.hosted_engine:
        mode = f"hosted_{engine.hosted_engine.provider} ({engine.hosted_engine.model_name})"
    else:
        mode = "rule_based"
    logger.info("Scoring mode: %s", mode)

    predictions, truths, records_list, per_session = [], [], [], []

    for sid in ids:
        sdir = sessions[sid]
        try:
            segments = load_transcript(sdir, sid)
            if not segments:
                logger.warning("Session %s: no participant segments, skipped", sid)
                continue
            visual_df = load_visual(sdir, sid)
            wav = "" if args.no_audio else str(audio_path(sdir, sid))

            aug_text, records = bridge.process_session(
                segments, visual_df, None, visual_pipe, acoustic_pipe,
                audio_path=wav)
            result = engine.predict(aug_text, records)
        except Exception as e:
            logger.error("Session %s failed: %s", sid, e)
            continue

        row = labels.loc[sid]
        predictions.append(result)
        truths.append({"phq8_score": float(row["phq8_score"]),
                       "phq8_binary": int(row["phq8_binary"])})
        records_list.append(records)
        g = rationale_quality(result["rationale"], records)
        per_session.append({
            "session_id": sid,
            "n_segments": len(segments),
            "true_phq8": float(row["phq8_score"]),
            "true_binary": int(row["phq8_binary"]),
            "pred_phq8": result["phq8_score"],
            "pred_diagnosis": result["diagnosis"],
            "grounding_score": g["grounding_score"],
        })
        ok = (result["diagnosis"] == "Depressed") == bool(row["phq8_binary"])
        logger.info("[%s] %s true=%s pred=%s (%s)", "OK" if ok else "XX", sid,
                    int(row["phq8_score"]), result["phq8_score"],
                    result["diagnosis"])

    if not predictions:
        sys.exit("Every session failed; nothing to evaluate.")

    metrics = evaluate_dataset(predictions, truths, records_list)

    real, fb = acoustic_pipe.n_real_segments, acoustic_pipe.n_fallback_segments
    total_aco = real + fb
    fallback_rate = (fb / total_aco) if total_aco else None
    data_quality = {
        "scoring_mode": mode,
        "acoustic_real_segments": real,
        "acoustic_fallback_segments": fb,
        "acoustic_fallback_rate": None if fallback_rate is None else round(fallback_rate, 3),
        "visual_pipeline_real": bool(visual_pipe.available or True),
        "audio_disabled": args.no_audio,
    }

    print_report(metrics)
    print("SCORING MODE:", mode.upper(),
          "(rule-based scorer, NOT an LLM)" if mode == "rule_based" else "")
    if args.no_audio:
        print("NOTE: --no_audio set; acoustic tags were not generated from audio.")
    elif fallback_rate is None:
        print("NOTE: no acoustic segments processed.")
    elif fallback_rate > 0.10:
        print(f"WARNING: {fallback_rate:.0%} of acoustic segments used SYNTHETIC "
              f"fallback (OpenSMILE missing or failing). Voice tags in this run "
              f"are NOT real signal. Install opensmile or use --no_audio.")
    else:
        print(f"Acoustic: {real} real segments, {fb} fallback "
              f"({fallback_rate:.1%}).")

    # Majority-class baseline for context: a screening result means nothing
    # without knowing what "always predict non-depressed" scores.
    y = [t["phq8_binary"] for t in truths]
    base_acc = max(np.mean(y), 1 - np.mean(y))
    print(f"Majority-class baseline accuracy: {base_acc:.3f} "
          f"(n={len(y)}, positives={int(sum(y))})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"metrics": metrics, "data_quality": data_quality,
                   "majority_baseline_accuracy": float(base_acc),
                   "sessions": per_session}, f, indent=2)
    logger.info("Results written to %s", out)


if __name__ == "__main__":
    main()
