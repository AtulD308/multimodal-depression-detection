"""
IM-CoT Sentinel — Live Interactive Linguistic Diagnostic CLI
Allows professors/evaluators to input any clinical dialogue utterance on the spot
and watch the 5 Semantic Bridge modules and clinical reasoning execute live.

Usage:
    python cli_test_text.py --text "I feel completely hopeless and nothing ever works out for me. I can't sleep."
    python cli_test_text.py --text "I had a great week, spent time with family and feeling optimistic."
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

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from semantic_bridge.bridge import SemanticBridge
from model.inference import InferenceEngine


def main():
    parser = argparse.ArgumentParser(description="Live interactive test on evaluator-provided text.")
    parser.add_argument("--text", type=str, required=True, help="Clinical dialogue utterance to evaluate.")
    args = parser.parse_args()

    input_text = args.text.strip()

    print("\n" + "=" * 80)
    print("   IM-CoT SENTINEL : LIVE ARBITRARY UTTERANCE EVALUATOR")
    print("=" * 80)
    print(f"[*] Input Text: \"{input_text}\"\n")

    bridge = SemanticBridge()
    engine = InferenceEngine()

    segments = [{"start": 0.0, "end": max(len(input_text.split()) * 0.4, 1.5), "text": input_text}]

    print("[*] Running Module 1: Emotion Tagger...")
    emo_tags = bridge.emotion_tagger.tag(input_text, {})
    print(f"    -> Emitted: {emo_tags}")

    print("[*] Running Module 2: VADER Sentiment & Polarity Analyzer...")
    sent_tags = bridge.sentiment.analyze(input_text)
    print(f"    -> Emitted: {sent_tags}")

    print("[*] Running Module 3: Cognitive Distortion Lexical Pattern Matcher...")
    cog_tags = bridge.cog_detector.detect(input_text)
    print(f"    -> Emitted: {cog_tags if cog_tags else '[Cog:NoneDetected]'}")

    print("[*] Running Module 4: Dialogue Structure & Latency...")
    dial_tags = bridge.dialogue.annotate(segments[0], None)
    print(f"    -> Emitted: {dial_tags}")

    print("[*] Running Module 5: Behavioral & Psychomotor Synthesizer...")
    beh_tags = ["[Beh:TextOnly]"]
    print(f"    -> Emitted: {beh_tags}")

    aug_text, records = bridge.process_text_only(segments)
    result = engine.predict(aug_text, records)

    print("\n" + "-" * 80)
    print("   CLINICAL REASONING & PREDICTION")
    print("-" * 80)
    print(f"   Clinical Diagnosis : {result.get('diagnosis')}")
    print(f"   PHQ-8 Severity Est : {result.get('phq8_score')} / 24 ({result.get('severity', '').upper()})")
    print(f"   Confidence Metric  : {round(result.get('confidence', 0.8) * 100)}%")
    print(f"\n   Generated Rationale:")
    for line in result.get("rationale", "").split("\n"):
        print(f"     {line}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
