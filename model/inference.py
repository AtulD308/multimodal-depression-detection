"""
Inference Engine — IM-CoT Sentinel
Runs QLoRA model or rule-based demo when no GPU / model weights available.
"""

import re
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, List
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SYSTEM_PROMPT, PHQ8_DEPRESSION_THRESHOLD, PHQ8_SEVERITY

def build_prompt(augmented_transcript: str) -> str:
    from config import SYSTEM_PROMPT
    return (
        f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n'
        f'{SYSTEM_PROMPT}<|eot_id|>\n'
        f'<|start_header_id|>user<|end_header_id|>\n'
        f'Please assess the following augmented clinical interview transcript '
        f'for depression screening:\n\n{augmented_transcript}<|eot_id|>\n'
        f'<|start_header_id|>assistant<|end_header_id|>\n'
    )


logger = logging.getLogger(__name__)


def get_severity_label(score: int) -> str:
    for (lo, hi), label in PHQ8_SEVERITY.items():
        if lo <= score <= hi:
            return label
    return "unknown"


class InferenceEngine:
    """
    Runs the fine-tuned Llama-3 model for depression screening.
    Falls back to a deterministic rule-based scorer when no model is loaded.
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "auto"):
        self.model_path = model_path
        self.model      = None
        self.tokenizer  = None
        self.loaded     = False
        if model_path and Path(model_path).exists():
            self._load(model_path, device)

    def _load(self, model_path: str, device: str):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel
            import torch
            logger.info("Loading checkpoint: %s", model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            base = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map=device,
                torch_dtype=torch.bfloat16,
            )
            self.model  = base
            self.loaded = True
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.warning("Model load failed (%s) — using rule-based fallback.", e)

    # ── Public API ─────────────────────────────────────────────────────────────

    def predict(self, augmented_transcript: str, segment_records: List[Dict] = None) -> Dict:
        """
        Return a structured prediction dict:
        {rationale, diagnosis, phq8_score, severity, confidence, processing_time_s}
        """
        t0 = time.time()
        if self.loaded:
            result = self._llm_predict(augmented_transcript)
        else:
            result = self._rule_based_predict(augmented_transcript, segment_records or [])
        result["processing_time_s"] = round(time.time() - t0, 2)
        result["severity"] = get_severity_label(result.get("phq8_score", 0))
        return result

    # ── LLM path ──────────────────────────────────────────────────────────────

    def _llm_predict(self, augmented_transcript: str) -> Dict:
        import torch
        prompt = build_prompt(augmented_transcript)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)
        return self._parse_output(generated)

    # ── Rule-based fallback ────────────────────────────────────────────────────

    def _rule_based_predict(self, transcript: str, records: List[Dict]) -> Dict:
        """
        Deterministic scorer for demo / no-GPU environments.
        Counts clinical tag signals across all annotated segments.
        """
        # Score accumulation
        score = 0
        signals = []

        depression_tags = {
            "[Beh:PsychomotorSlowing]": (3, "psychomotor slowing"),
            "[Beh:Anhedonia]":          (3, "anhedonia"),
            "[Beh:Dysphoria]":          (2, "dysphoric affect"),
            "[Beh:AffectiveFlattening]":(2, "affective flattening"),
            "[Cog:Absolutist":          (2, "absolutist cognitive distortions"),
            "[Cog:Catastrophising]":    (2, "catastrophising"),
            "[Cog:Overgeneralisation]": (1, "overgeneralisation"),
            "[Cog:Rumination]":         (2, "ruminative thinking"),
            "[Emo:Sad]":                (1, "expressed sadness"),
            "[Emo:Fatigued]":           (1, "reported fatigue"),
            "[Emo:Numb]":               (2, "emotional numbness"),
            "[Sent:StronglyNegative]":  (2, "strongly negative sentiment"),
            "[Sent:Negative]":          (1, "negative sentiment"),
            "[Voice:Monotone]":         (2, "vocal monotony"),
            "[Voice:Quiet]":            (1, "reduced loudness"),
            "[Facial:Frowning]":        (1, "facial frowning"),
            "[Facial:ReducedSmile]":    (1, "reduced smiling"),
            "[Gaze:Downward]":          (2, "downward gaze"),
            "[Dial:LongPause]":         (1, "long response latency"),
            "[Dial:MinimalResponse]":   (1, "minimal verbal responses"),
        }

        hit_signals = set()
        for tag, (weight, label) in depression_tags.items():
            if tag in transcript:
                count = transcript.count(tag)
                score += weight * min(count, 3)   # cap at 3 occurrences
                if label not in hit_signals:
                    hit_signals.add(label)
                    signals.append((weight * min(count, 3), label))

        signals.sort(reverse=True)
        phq8 = min(int(score * 0.7), 24)
        is_depressed = phq8 >= PHQ8_DEPRESSION_THRESHOLD

        # Build rationale
        top_signals = [s[1] for s in signals[:6]]
        rationale = self._build_rationale(top_signals, phq8, is_depressed)

        return {
            "rationale":  rationale,
            "diagnosis":  "Depressed" if is_depressed else "Non-Depressed",
            "phq8_score": phq8,
            "confidence": round(min(0.55 + len(signals) * 0.04, 0.95), 2),
            "mode":       "rule_based",
        }

    def _build_rationale(self, signals: List[str], phq8: int, depressed: bool) -> str:
        sev = get_severity_label(phq8)
        if not signals:
            return (
                "No significant depression markers were detected across verbal, "
                "acoustic, or facial behavioral channels. Presentation is consistent "
                f"with a {sev} depression level (PHQ-8 estimate: {phq8})."
            )
        sig_str = "; ".join(signals)
        if depressed:
            return (
                f"The patient demonstrates a convergent cluster of depression-related "
                f"behavioral markers across multiple channels: {sig_str}. "
                f"These observations map to DSM-5 criteria including psychomotor retardation, "
                f"anhedonia, and dysphoric affect. The sustained co-occurrence of cognitive "
                f"distortions alongside vocal and facial behavioral changes is consistent with "
                f"a {sev} presentation. PHQ-8 severity estimate: {phq8}."
            )
        else:
            return (
                f"Some stress-related markers are present ({sig_str}), but they do not "
                f"meet the threshold or pattern consistent with clinical MDD. The behavioral "
                f"presentation is more indicative of subclinical distress. "
                f"PHQ-8 estimate: {phq8} ({sev} range)."
            )

    # ── Output parser ─────────────────────────────────────────────────────────

    def _parse_output(self, text: str) -> Dict:
        rationale = ""
        diagnosis = "Non-Depressed"
        phq8      = 0

        m = re.search(r"<rationale>(.*?)</rationale>", text, re.DOTALL)
        if m:
            rationale = m.group(1).strip()

        m = re.search(r"<diagnosis>(.*?)</diagnosis>", text, re.DOTALL)
        if m:
            raw = m.group(1).strip()
            diagnosis = "Depressed" if "depressed" in raw.lower() and "non" not in raw.lower() else "Non-Depressed"

        m = re.search(r"<phq8_score>(\d+)</phq8_score>", text)
        if m:
            phq8 = max(0, min(int(m.group(1)), 24))

        if not rationale:
            rationale = text.strip()

        return {
            "rationale":  rationale,
            "diagnosis":  diagnosis,
            "phq8_score": phq8,
            "confidence": 0.84,
            "mode":       "llm",
        }
