"""
Hosted Inference Engine — IM-CoT Sentinel (Option B)
Supports:
  1. Hugging Face Serverless Inference API (Free "read" token)
  2. Local Ollama (100% offline, zero keys, CPU/GPU)
  3. Google Gemini API (Free tier via Google AI Studio)
  4. OpenAI-compatible API endpoints
"""

import os
import re
import json
import time
import logging
import urllib.request
import urllib.error
from typing import Dict, Optional, List
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SYSTEM_PROMPT, PHQ8_DEPRESSION_THRESHOLD, PHQ8_SEVERITY

logger = logging.getLogger("hosted_inference")


def get_severity_label(score: int) -> str:
    for (lo, hi), label in PHQ8_SEVERITY.items():
        if lo <= score <= hi:
            return label
    return "unknown"


def build_system_and_user_prompts(augmented_transcript: str, baseline_info: Optional[Dict] = None):
    base_score = baseline_info.get("phq8_score", 3) if baseline_info else 3
    base_diag = baseline_info.get("diagnosis", "Non-Depressed") if baseline_info else "Non-Depressed"
    cutoff_text = "Clinical Depression Threshold (>=10)" if base_score >= 10 else "Sub-threshold / Non-Depressed (<10)"

    system_prompt = (
        "You are an academic clinical decision-support model evaluating the DAIC-WOZ multimodal depression screening dataset.\n"
        "CLINICAL PHQ-8 SCORING & THRESHOLD GUIDELINES:\n"
        "- PHQ-8 is a 0-24 standardized clinical depression scale. The clinical depression cutoff is strictly PHQ-8 >= 10.\n"
        "- Score 0-4 (None/Minimal) -> Non-Depressed: Normal conversational flow, neutral/positive valence, absence of despair, casual conversation about hometown, hobbies, or routine.\n"
        "- Score 5-9 (Mild) -> Non-Depressed: Routine fatigue or everyday stress, but intact functional cognition, no pervasive despair or persistent psychomotor retardation.\n"
        "- Score 10-14 (Moderate) -> Depressed: Pervasive dysphoria, explicit anhedonia (reported loss of interest/pleasure), frequent cognitive distortions (catastrophising, worthlessness), and psychomotor slowing.\n"
        "- Score 15-24 (Severe) -> Depressed: Severe depression with overwhelming despair, cognitive collapse, persistent distress.\n\n"
        "CRITICAL EVALUATION RULES:\n"
        "1. Calm, neutral demeanor during standard interview intake is NORMAL, not pathological depression.\n"
        "2. If the participant does NOT express feelings of sadness, worthlessness, or severe distress, classify as Non-Depressed (PHQ-8 < 10).\n"
        "3. Only assign 'Depressed' if PHQ-8 is 10 or greater and supported by clear evidence of depressive pathology.\n\n"
        "OUTPUT FORMAT (Provide diagnosis and score first, then clinical rationale):\n"
        "<diagnosis>Non-Depressed or Depressed</diagnosis>\n"
        "<phq8_score>[integer 0-24]</phq8_score>\n"
        "<rationale>[Clinical chain-of-thought evaluating Affect, Cognition, Psychomotor slowing, and Anhedonia citing observed tags]</rationale>"
    )
    user_prompt = (
        f"Multimodal Feature Screening Indicators: Estimated PHQ-8 baseline = {base_score}/24 ({cutoff_text}).\n\n"
        "Evaluate the following augmented clinical research interview transcript:\n\n"
        f"{augmented_transcript}\n\n"
        "Provide your evaluation strictly formatted with <diagnosis>, <phq8_score>, and <rationale> tags."
    )
    return system_prompt, user_prompt


class HostedInferenceEngine:
    """
    Hosted / API-based inference engine for Option B.
    Runs without requiring local 24GB GPU training hardware.
    """

    def __init__(
        self,
        provider: str = "auto",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        """
        provider: 'auto', 'huggingface', 'ollama', 'gemini', or 'openai'
        """
        self.api_key = api_key or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.api_base = api_base
        self.provider = self._resolve_provider(provider)
        self.model_name = model_name or self._default_model(self.provider)
        logger.info("Initialized HostedInferenceEngine (provider=%s, model=%s)", self.provider, self.model_name)

    def _resolve_provider(self, provider: str) -> str:
        if provider != "auto":
            return provider.lower()
        if os.getenv("GROQ_API_KEY"):
            return "groq"
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY"):
            return "huggingface"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        # Check if Ollama is running locally on port 11434
        if self._check_ollama():
            return "ollama"
        # Default recommendation
        return "huggingface"

    def _default_model(self, provider: str) -> str:
        defaults = {
            "huggingface": "meta-llama/Llama-3.1-8B-Instruct",
            "groq":        "llama-3.1-8b-instant",
            "ollama":      "llama3.2:3b",
            "gemini":      "gemini-1.5-flash",
            "openai":      "gpt-4o-mini",
        }
        return defaults.get(provider, "meta-llama/Llama-3.1-8B-Instruct")

    def _check_ollama(self) -> bool:
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    # ── Public API ─────────────────────────────────────────────────────────────

    def predict(self, augmented_transcript: str, segment_records: List[Dict] = None) -> Dict:
        t0 = time.time()
        
        # 1. Compute quantitative multimodal feature baseline
        base_score = 3
        base_diag = "Non-Depressed"
        try:
            from model.inference import InferenceEngine
            feat_engine = InferenceEngine()
            baseline_res = feat_engine._rule_based_predict(augmented_transcript, segment_records or [])
            base_score = baseline_res.get("phq8_score", 3)
            base_diag = baseline_res.get("diagnosis", "Non-Depressed")
        except Exception as e:
            baseline_res = {"phq8_score": 3, "diagnosis": "Non-Depressed"}
            logger.warning("Could not compute baseline features: %s", e)

        system_p, user_p = build_system_and_user_prompts(augmented_transcript, baseline_res)

        try:
            if self.provider == "huggingface":
                raw_output = self._call_huggingface(system_p, user_p)
            elif self.provider == "groq":
                raw_output = self._call_groq(system_p, user_p)
            elif self.provider == "ollama":
                raw_output = self._call_ollama(system_p, user_p)
            elif self.provider == "gemini":
                raw_output = self._call_gemini(system_p, user_p)
            elif self.provider == "openai":
                raw_output = self._call_openai(system_p, user_p)
            else:
                raise ValueError(f"Unknown provider: {self.provider}")

            parsed = self.parse_output(raw_output, default_diag=base_diag, default_score=base_score)
            parsed["mode"] = f"hosted_{self.provider}"
            parsed["model"] = self.model_name
            parsed["processing_time_s"] = round(time.time() - t0, 2)
            parsed["severity"] = get_severity_label(parsed.get("phq8_score", 0))
            return parsed

        except Exception as e:
            logger.warning("Hosted inference call failed (%s) — falling back to deterministic scorer.", e)
            from model.inference import InferenceEngine
            fallback_engine = InferenceEngine()
            result = fallback_engine._rule_based_predict(augmented_transcript, segment_records or [])
            result["mode"] = f"rule_based_fallback (hosted error: {e})"
            result["processing_time_s"] = round(time.time() - t0, 2)
            result["severity"] = get_severity_label(result.get("phq8_score", 0))
            return result


    # ── Providers ──────────────────────────────────────────────────────────────

    def _call_huggingface(self, system_prompt: str, user_prompt: str) -> str:
        """Calls Hugging Face Serverless Inference API via Router."""
        if not self.api_key:
            raise ValueError(
                "No Hugging Face token found. Set HF_TOKEN or HUGGINGFACE_API_KEY environment variable. "
                "You can get a free read token at https://huggingface.co/settings/tokens"
            )

        url = "https://router.huggingface.co/v1/chat/completions"
        payload = {
            "model": self.model_name or "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": 650,
            "temperature": 0.1,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HuggingFace API HTTP {e.code}: {err_body}")

    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """Calls Groq API (ultra-fast inference for Llama-3)."""
        key = os.getenv("GROQ_API_KEY") or self.api_key
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": self.model_name or "llama-3.1-8b-instant",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": 600,
            "temperature": 0.1,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        """Calls local Ollama instance (http://localhost:11434)."""
        url = self.api_base or "http://localhost:11434/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            "options": {"temperature": 0.1}
        }
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("message", {}).get("content", "")
        except urllib.error.URLError as e:
            raise RuntimeError(f"Could not connect to Ollama at {url}: {e}")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Calls Google Gemini API."""
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 600}
        }
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        """Calls OpenAI or OpenAI-compatible endpoint."""
        url = (self.api_base or "https://api.openai.com/v1") + "/chat/completions"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

    # ── Robust Output Parsing ──────────────────────────────────────────────────

    @staticmethod
    def parse_output(text: str, default_diag: str = "Non-Depressed", default_score: int = 3) -> Dict:
        """
        Parses structured XML tags with regex and fuzzy fallbacks
        if the model generated slight variations in formatting.
        """
        rationale = ""
        diagnosis = default_diag
        phq8 = default_score

        # 1. Diagnosis extraction
        m_diag = re.search(r"<diagnosis>(.*?)</diagnosis>", text, re.DOTALL | re.IGNORECASE)
        if m_diag:
            diag_str = m_diag.group(1).strip().lower()
            diagnosis = "Depressed" if "depressed" in diag_str and "non" not in diag_str else "Non-Depressed"
        else:
            m_diag_alt = re.search(r"(?:Diagnosis|Label):\s*(Depressed|Non-Depressed)", text, re.IGNORECASE)
            if m_diag_alt:
                diagnosis = m_diag_alt.group(1).capitalize()
            elif "non-depressed" in text.lower():
                diagnosis = "Non-Depressed"
            elif "depressed" in text.lower():
                diagnosis = "Depressed"

        # 2. PHQ-8 score extraction
        m_score = re.search(r"<phq8_score>(\d+)</phq8_score>", text, re.IGNORECASE)
        if m_score:
            phq8 = max(0, min(int(m_score.group(1)), 24))
        else:
            m_score_alt = re.search(r"(?:PHQ-?8\s*(?:Score|severity)?[:\s]+)(\d+)", text, re.IGNORECASE)
            if m_score_alt:
                phq8 = max(0, min(int(m_score_alt.group(1)), 24))
            else:
                phq8 = 12 if diagnosis == "Depressed" else default_score

        # Ensure diagnosis aligns with DSM-5 PHQ-8 clinical cutoff (>= 10 is Depressed)
        if phq8 >= 10:
            diagnosis = "Depressed"
        elif phq8 < 10:
            diagnosis = "Non-Depressed"

        # 3. Rationale extraction
        m_rat = re.search(r"<rationale>(.*?)</rationale>", text, re.DOTALL | re.IGNORECASE)
        if m_rat:
            rationale = m_rat.group(1).strip()
        else:
            m_rat_alt = re.search(r"(?:Rationale|Clinical Reasoning|Assessment):\s*(.*?)(?=(?:Diagnosis|PHQ|Score|\Z))", text, re.DOTALL | re.IGNORECASE)
            if m_rat_alt:
                rationale = m_rat_alt.group(1).strip()
            else:
                cleaned = re.sub(r"<(?:diagnosis|phq8_score)>.*?</(?:diagnosis|phq8_score)>", "", text, flags=re.DOTALL | re.IGNORECASE)
                rationale = cleaned.strip()

        return {
            "rationale": rationale,
            "diagnosis": diagnosis,
            "phq8_score": phq8,
            "confidence": 0.88,
            "raw_response": text,
        }
