"""
End-to-end synthetic demo for IM-CoT Sentinel.

Pipeline:
    synthetic segments
        -> VisualPipeline / AcousticPipeline (synthetic feature fallback,
           since no real video/audio files exist for these sessions)
        -> SemanticBridge.process_session()   [REAL logic, no fallback]
        -> InferenceEngine (rule_based mode, since no trained LoRA
           checkpoint / GPU is expected to exist for this demo)
        -> evaluation.metrics.evaluate_dataset()

This proves every module import, data-shape contract, and function
signature in the pipeline is correct end-to-end BEFORE spending time
on real DAIC-WOZ session parsing. It uses NO real DAIC-WOZ data and
makes NO accuracy claims about the real system -- the ground truth
here is hand-authored and only exists to exercise evaluation/metrics.py.

Run:
    python run_synthetic_demo.py
"""

import json
import logging
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("demo")

from pipelines import VisualPipeline, AcousticPipeline
from semantic_bridge import SemanticBridge
from model.inference import InferenceEngine
from evaluation.metrics import evaluate_dataset, print_report, rationale_quality
from data.synthetic_sessions import ALL_SESSIONS


def run():
    visual_pipe = VisualPipeline()      # no OpenFace binary -> synthetic fallback (logged)
    acoustic_pipe = AcousticPipeline()  # no opensmile package -> synthetic fallback (logged)
    bridge = SemanticBridge()
    engine = InferenceEngine(model_path=None)  # no checkpoint -> rule_based fallback

    predictions = []
    ground_truth = []
    segment_records_list = []
    per_session_report = []

    for session in ALL_SESSIONS:
        sid = session["session_id"]
        segments = session["segments"]

        # Each synthetic session gets its own deterministic synthetic
        # visual feature stream, keyed by session_id so the "video"
        # differs per session (mirrors _synthetic_features' hash-based seeding).
        visual_df = visual_pipe.process(video_path=f"synthetic/{sid}.mp4")

        augmented_text, records = bridge.process_session(
            segments, visual_df, None, visual_pipe, acoustic_pipe
        )
        result = engine.predict(augmented_text, records)
        grounding = rationale_quality(result["rationale"], records)

        predictions.append(result)
        ground_truth.append({
            "phq8_score": session["phq8_score"],
            "phq8_binary": session["phq8_binary"],
        })
        segment_records_list.append(records)

        per_session_report.append({
            "session_id": sid,
            "true_phq8": session["phq8_score"],
            "true_binary": session["phq8_binary"],
            "pred_phq8": result["phq8_score"],
            "pred_diagnosis": result["diagnosis"],
            "severity": result["severity"],
            "confidence": result["confidence"],
            "grounding_score": grounding["grounding_score"],
            "rationale": result["rationale"],
        })

    metrics = evaluate_dataset(predictions, ground_truth, segment_records_list)

    print("\n" + "─" * 70)
    print("PER-SESSION RESULTS")
    print("─" * 70)
    for r in per_session_report:
        match = "✓" if (r["pred_diagnosis"] == "Depressed") == bool(r["true_binary"]) else "✗"
        print(f"[{match}] {r['session_id']:10s} "
              f"true_PHQ8={r['true_phq8']:>2d}  pred_PHQ8={r['pred_phq8']:>2d}  "
              f"pred={r['pred_diagnosis']:<13s} grounding={r['grounding_score']:.2f}")

    print_report(metrics)

    out_path = Path(__file__).parent / "data" / "synthetic_demo_results.json"
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "sessions": per_session_report}, f, indent=2)
    logger.info("Full results written to %s", out_path)

    print("\nExample augmented transcript segment (SYN_D01, first 2 lines):")
    print("─" * 70)
    demo_session = ALL_SESSIONS[0]
    visual_df = visual_pipe.process(f"synthetic/{demo_session['session_id']}.mp4")
    aug_text, _ = bridge.process_session(
        demo_session["segments"], visual_df, None, visual_pipe, acoustic_pipe
    )
    print("\n\n".join(aug_text.split("\n\n")[:2]))


if __name__ == "__main__":
    run()
