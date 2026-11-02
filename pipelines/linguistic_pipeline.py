"""
Linguistic Pipeline — OpenAI Whisper large-v3
Produces word-level timestamped transcripts.
Falls back to demo text when Whisper or GPU is unavailable.
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Optional
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import WHISPER_MODEL, WHISPER_LANGUAGE

logger = logging.getLogger(__name__)


DEMO_SEGMENTS = [
    {"start": 0.0,  "end": 5.2,  "text": "I just feel like nothing ever works out for me. It's always the same."},
    {"start": 5.5,  "end": 10.1, "text": "I haven't really been sleeping well. I keep waking up at like three in the morning."},
    {"start": 10.8, "end": 16.3, "text": "I don't know... I just feel hopeless most of the time. Nothing seems to help."},
    {"start": 17.0, "end": 22.0, "text": "I used to enjoy cooking but now I just... can't find the energy for anything."},
    {"start": 22.5, "end": 28.1, "text": "Nobody really understands what I'm going through. I feel completely alone."},
    {"start": 29.0, "end": 34.5, "text": "I haven't been going out much. Just staying home mostly. It feels pointless."},
    {"start": 35.0, "end": 40.0, "text": "Sometimes I wonder if things will ever get better. I just... I don't know."},
    {"start": 41.2, "end": 46.8, "text": "My concentration is terrible. I can't focus on anything for more than a few minutes."},
    {"start": 47.5, "end": 52.0, "text": "I feel worthless a lot of the time. Like I'm a burden to everyone around me."},
    {"start": 52.8, "end": 58.0, "text": "I've been having thoughts about just... disappearing. Not suicide but just... not being here."},
]


class LinguisticPipeline:
    """
    Runs Whisper transcription with word-level timestamps.
    Each returned segment is a dict: {start, end, text, words}.
    """

    def __init__(self, model_size: str = WHISPER_MODEL):
        self.model_size = model_size
        self.model = self._load_whisper()

    def _load_whisper(self):
        try:
            import whisper
            model = whisper.load_model(self.model_size)
            logger.info("Whisper %s loaded.", self.model_size)
            return model
        except Exception as e:
            logger.warning("Whisper unavailable (%s) — using demo transcripts.", e)
            return None

    # ── Public API ────────────────────────────────────────────────────────────

    def transcribe(self, audio_path: str) -> List[Dict]:
        """Return list of segment dicts with start/end/text/words."""
        if self.model is not None:
            return self._run_whisper(audio_path)
        logger.info("Using demo transcript for: %s", audio_path)
        return DEMO_SEGMENTS

    def transcribe_text(self, raw_text: str) -> List[Dict]:
        """Wrap raw text input as fake segments (useful for text-only mode)."""
        sentences = re.split(r'(?<=[.!?])\s+', raw_text.strip())
        segments = []
        t = 0.0
        for s in sentences:
            word_count = len(s.split())
            duration = max(word_count * 0.35, 1.0)
            segments.append({"start": t, "end": t + duration, "text": s, "words": []})
            t += duration + 0.5
        return segments

    # ── Private helpers ───────────────────────────────────────────────────────

    def _run_whisper(self, audio_path: str) -> List[Dict]:
        try:
            result = self.model.transcribe(
                audio_path,
                language=WHISPER_LANGUAGE,
                word_timestamps=True,
                verbose=False,
            )
            segments = []
            for seg in result.get("segments", []):
                segments.append({
                    "start": seg["start"],
                    "end":   seg["end"],
                    "text":  seg["text"].strip(),
                    "words": seg.get("words", []),
                })
            return segments
        except Exception as e:
            logger.error("Whisper transcription failed: %s", e)
            return DEMO_SEGMENTS
