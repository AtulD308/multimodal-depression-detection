"""
Enhanced Semantic Bridge (NLP-centric version)
Converts visual + acoustic + linguistic signals into rich text annotations.

Five annotation modules:
  1. EmotionTagger          — valence / arousal / discrete emotion labels
  2. SentimentAnalyzer      — polarity + subjectivity
  3. CognitiveDistortionDetector — absolutist / all-or-nothing / catastrophising
  4. DialogueAnnotator      — turn structure, response latency, pause ratio
  5. BehavioralEncoder      — psychomotor descriptors from AV features

All outputs are plain text tokens that feed directly into the LLM.
"""

import re
import logging
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ABSOLUTIST_LEXICON, NEGATION_PATTERNS, RUMINATION_MARKERS

logger = logging.getLogger(__name__)

# ── optional NLP libraries (graceful fallback) ─────────────────────────────────

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    HAS_VADER = True
except ImportError:
    HAS_VADER = False
    logger.warning("vaderSentiment not installed — using rule-based sentiment.")

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False


# ══════════════════════════════════════════════════════════════════════════════
# 1. EMOTION TAGGER
# ══════════════════════════════════════════════════════════════════════════════

EMOTION_LEXICON = {
    "sad":      ["sad", "unhappy", "miserable", "depressed", "gloomy", "hopeless",
                 "tears", "crying", "grief", "sorrow", "heartbroken"],
    "anxious":  ["anxious", "worried", "nervous", "scared", "panic", "afraid",
                 "dread", "fear", "terrified", "uneasy", "tense"],
    "angry":    ["angry", "furious", "rage", "mad", "irritated", "annoyed",
                 "frustrated", "resentful", "bitter"],
    "happy":    ["happy", "joyful", "excited", "glad", "pleased", "delighted",
                 "great", "wonderful", "fantastic", "love"],
    "fatigued": ["tired", "exhausted", "drained", "sleepy", "fatigue", "weary",
                 "no energy", "can't get up", "heavy"],
    "numb":     ["numb", "empty", "hollow", "blank", "nothing", "disconnected",
                 "don't feel", "robot", "zombie"],
}

AU_EMOTION_MAP = {
    "sad":     lambda s: s.get("AU04_r_mean", 0) > 1.8 and s.get("AU15_r_mean", 0) > 1.2,
    "happy":   lambda s: s.get("AU06_r_mean", 0) > 1.0 and s.get("AU12_r_mean", 0) > 1.0,
    "angry":   lambda s: s.get("AU04_r_mean", 0) > 2.5 and s.get("AU07_r_mean", 0) > 1.5,
    "fearful": lambda s: s.get("AU01_r_mean", 0) > 1.5 and s.get("AU05_r_mean", 0) > 1.0,
}

class EmotionTagger:
    def tag(self, text: str, visual_stats: Dict) -> List[str]:
        tags = []
        text_l = text.lower()
        lexicon_hits = {}
        for emotion, words in EMOTION_LEXICON.items():
            count = sum(1 for w in words if w in text_l)
            if count > 0:
                lexicon_hits[emotion] = count

        for emotion, rule in AU_EMOTION_MAP.items():
            if rule(visual_stats):
                lexicon_hits[emotion] = lexicon_hits.get(emotion, 0) + 2

        if lexicon_hits:
            top = sorted(lexicon_hits, key=lexicon_hits.get, reverse=True)[:2]
            for e in top:
                tags.append(f"[Emo:{e.capitalize()}]")
        else:
            tags.append("[Emo:Neutral]")

        # Valence estimate
        if HAS_VADER:
            scores = _vader.polarity_scores(text)
            if scores["compound"] < -0.4:
                tags.append("[Valence:Negative]")
            elif scores["compound"] > 0.3:
                tags.append("[Valence:Positive]")
            else:
                tags.append("[Valence:Neutral]")

        return tags


# ══════════════════════════════════════════════════════════════════════════════
# 2. SENTIMENT POLARITY ANALYZER
# ══════════════════════════════════════════════════════════════════════════════

class SentimentAnalyzer:
    def analyze(self, text: str) -> List[str]:
        tags = []
        if HAS_VADER:
            scores = _vader.polarity_scores(text)
            compound = scores["compound"]
            if compound <= -0.5:
                tags.append("[Sent:StronglyNegative]")
            elif compound <= -0.1:
                tags.append("[Sent:Negative]")
            elif compound >= 0.5:
                tags.append("[Sent:StronglyPositive]")
            elif compound >= 0.1:
                tags.append("[Sent:Positive]")
            else:
                tags.append("[Sent:Neutral]")
        else:
            neg_words = ["not", "never", "no", "nothing", "hopeless", "worthless",
                         "terrible", "awful", "horrible", "bad", "hate"]
            neg_count = sum(1 for w in neg_words if w in text.lower().split())
            if neg_count >= 3:
                tags.append("[Sent:StronglyNegative]")
            elif neg_count >= 1:
                tags.append("[Sent:Negative]")
            else:
                tags.append("[Sent:Neutral]")

        if HAS_TEXTBLOB:
            tb = TextBlob(text)
            subjectivity = tb.sentiment.subjectivity
            if subjectivity > 0.7:
                tags.append("[Sent:HighSubjectivity]")
            elif subjectivity < 0.3:
                tags.append("[Sent:LowSubjectivity]")
        return tags


# ══════════════════════════════════════════════════════════════════════════════
# 3. COGNITIVE DISTORTION DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

CATASTROPHISING = [
    "disaster", "catastrophe", "terrible", "end of world", "ruined", "destroyed",
    "can't take it", "unbearable", "worst thing", "devastating"
]
ALL_OR_NOTHING = [
    "perfect", "total failure", "complete success", "either", "or nothing",
    "black and white", "all or nothing", "if not perfect"
]
OVERGENERALISATION = ["always", "never", "every time", "nobody", "everybody", "no one"]
MIND_READING = ["they think", "she thinks", "he thinks", "everyone thinks", "they know"]
FORTUNE_TELLING = ["will never", "won't ever", "always be", "nothing will change"]

class CognitiveDistortionDetector:
    def detect(self, text: str) -> List[str]:
        tags = []
        text_l = text.lower()
        words = set(text_l.split())

        # Absolutist / over-generalisation
        if ABSOLUTIST_LEXICON & words:
            hits = ABSOLUTIST_LEXICON & words
            tags.append(f"[Cog:Absolutist({','.join(list(hits)[:2])})]")

        # Catastrophising
        if any(c in text_l for c in CATASTROPHISING):
            tags.append("[Cog:Catastrophising]")

        # All-or-nothing
        if any(a in text_l for a in ALL_OR_NOTHING):
            tags.append("[Cog:AllOrNothing]")

        # Overgeneralisation (standalone check)
        og_hits = [o for o in OVERGENERALISATION if o in text_l]
        if og_hits:
            tags.append("[Cog:Overgeneralisation]")

        # Mind reading
        if any(m in text_l for m in MIND_READING):
            tags.append("[Cog:MindReading]")

        # Fortune telling
        if any(f in text_l for f in FORTUNE_TELLING):
            tags.append("[Cog:FortuneTelling]")

        # Negation density
        neg_density = sum(1 for n in NEGATION_PATTERNS if n in text_l) / max(len(text.split()), 1)
        if neg_density > 0.08:
            tags.append("[Cog:HighNegationDensity]")

        # Rumination
        if any(r in text_l for r in RUMINATION_MARKERS):
            tags.append("[Cog:Rumination]")

        return tags


# ══════════════════════════════════════════════════════════════════════════════
# 4. DIALOGUE STRUCTURE ANNOTATOR
# ══════════════════════════════════════════════════════════════════════════════

class DialogueAnnotator:
    def annotate(self, segment: Dict, prev_segment: Dict = None) -> List[str]:
        tags = []
        duration = segment["end"] - segment["start"]
        text = segment.get("text", "")
        word_count = len(text.split())

        # Response latency (gap from previous segment)
        if prev_segment:
            latency = segment["start"] - prev_segment["end"]
            if latency > 3.0:
                tags.append("[Dial:LongPause]")
            elif latency > 1.5:
                tags.append("[Dial:ModPause]")
            else:
                tags.append("[Dial:Fluent]")
        else:
            tags.append("[Dial:FirstTurn]")

        # Utterance length
        if word_count < 5:
            tags.append("[Dial:MinimalResponse]")
        elif word_count > 40:
            tags.append("[Dial:Elaborative]")

        # Hedging and uncertainty markers
        hedge_words = ["maybe", "perhaps", "i think", "i guess", "sort of", "kind of",
                       "not sure", "i don't know", "i suppose"]
        if any(h in text.lower() for h in hedge_words):
            tags.append("[Dial:Hedging]")

        # Filler / disfluency
        fillers = ["um", "uh", "er", "hmm", "ah", "like,"]
        filler_count = sum(1 for f in fillers if f in text.lower())
        if filler_count >= 2:
            tags.append("[Dial:Disfluent]")

        # Question response vs self-disclosure
        if text.strip().endswith("?"):
            tags.append("[Dial:Question]")
        elif "i " in text.lower()[:20]:
            tags.append("[Dial:SelfDisclosure]")

        return tags


# ══════════════════════════════════════════════════════════════════════════════
# 5. BEHAVIORAL DESCRIPTOR ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class BehavioralEncoder:
    def encode(self, visual_tags: List[str], acoustic_tags: List[str],
               speaking_rate_tag: str, pause_tag: str) -> List[str]:
        tags = []
        all_av = visual_tags + acoustic_tags

        # Psychomotor retardation cluster
        retardation_signals = sum([
            "[Voice:Monotone]" in acoustic_tags,
            "[Gaze:Downward]" in visual_tags,
            "[Facial:BluntedAffect]" in visual_tags,
            "Slow" in speaking_rate_tag,
            "LongPause" in pause_tag,
        ])
        if retardation_signals >= 3:
            tags.append("[Beh:PsychomotorSlowing]")
        elif retardation_signals >= 2:
            tags.append("[Beh:MildPsychomotorSlowing]")

        # Anhedonia cluster: requires flattened affect combined with depressive/monotone cues
        if "[Facial:BluntedAffect]" in visual_tags and any(t in all_av for t in ["[Voice:Monotone]", "[Gaze:Downward]", "[Emo:Sad]", "[Emo:Numb]"]):
            tags.append("[Beh:Anhedonia]")

        # Anxiety cluster
        anxiety_signals = sum([
            "[Voice:Jittery]" in acoustic_tags,
            "[Facial:FrequentBlinking]" in visual_tags,
            "[Voice:Breathy]" in acoustic_tags,
        ])
        if anxiety_signals >= 2:
            tags.append("[Beh:AnxietyIndicators]")

        # Affective flattening
        if "[Facial:BluntedAffect]" in visual_tags and "[Voice:Quiet]" in acoustic_tags:
            tags.append("[Beh:AffectiveFlattening]")

        # Dysphoria
        if "[Facial:Frowning]" in visual_tags and "[Facial:LipCornerDepression]" in visual_tags:
            tags.append("[Beh:Dysphoria]")

        if not tags:
            tags.append("[Beh:NoClinicalMarkers]")
        return tags


# ══════════════════════════════════════════════════════════════════════════════
# MAIN SEMANTIC BRIDGE
# ══════════════════════════════════════════════════════════════════════════════

class SemanticBridge:
    """
    Orchestrates all five NLP annotation modules and serialises
    the output into an augmented transcript (pure text).
    """

    def __init__(self):
        self.emotion_tagger   = EmotionTagger()
        self.sentiment        = SentimentAnalyzer()
        self.cog_detector     = CognitiveDistortionDetector()
        self.dialogue         = DialogueAnnotator()
        self.behavioral       = BehavioralEncoder()

    def process_session(
        self,
        segments:      List[Dict],
        visual_df,
        acoustic_df,
        visual_pipe,
        acoustic_pipe,
        audio_path: str = "",
    ) -> Tuple[str, List[Dict]]:
        """
        Build the full augmented transcript for one interview session.

        audio_path: path to the session's real .wav file. FIX: previously an
        empty string was always passed to acoustic_pipe.process_segment(),
        so on real data OpenSMILE failed on every segment and silently fell
        back to synthetic features. Pass the real path here.

        Returns:
            augmented_text: str — the full annotated transcript for LLM input
            segment_records: List[Dict] — per-segment annotation records
        """
        aug_lines   = []
        records     = []
        prev_seg    = None

        for i, seg in enumerate(segments):
            t_start = seg["start"]
            t_end   = seg["end"]
            text    = seg.get("text", "").strip()
            if not text:
                continue

            # ── Extract window stats ──────────────────────────────────────────
            vis_stats  = visual_pipe.extract_window(visual_df, t_start, t_end)
            aco_df_seg = acoustic_pipe.process_segment(audio_path, t_start, t_end)

            # ── Module 1 & 5: Visual and acoustic raw tags ───────────────────
            vis_tags = visual_pipe.to_semantic_tags(vis_stats)
            aco_tags = acoustic_pipe.to_semantic_tags(aco_df_seg)

            word_count = len(text.split())
            duration   = max(t_end - t_start, 0.1)
            spk_tag    = acoustic_pipe.speaking_rate_tag(word_count, duration)

            # ── Module 4: Dialogue structure ─────────────────────────────────
            dial_tags  = self.dialogue.annotate(seg, prev_seg)
            pause_tag  = "[Speech:FrequentPauses]" if "[Dial:LongPause]" in dial_tags else "[Speech:FluentPacing]"

            # ── Module 1: Emotion tagger ──────────────────────────────────────
            emo_tags   = self.emotion_tagger.tag(text, vis_stats)

            # ── Module 2: Sentiment ───────────────────────────────────────────
            sent_tags  = self.sentiment.analyze(text)

            # ── Module 3: Cognitive distortions ──────────────────────────────
            cog_tags   = self.cog_detector.detect(text)

            # ── Module 5: Behavioral encoder ─────────────────────────────────
            beh_tags   = self.behavioral.encode(vis_tags, aco_tags, spk_tag, pause_tag)

            # ── Serialise in canonical order ──────────────────────────────────
            all_tags = (
                emo_tags + sent_tags + cog_tags +
                dial_tags + beh_tags +
                vis_tags + aco_tags +
                [spk_tag, pause_tag]
            )
            tag_str  = " ".join(all_tags)
            aug_line = f"{tag_str}\nPatient: {text}"
            aug_lines.append(aug_line)

            records.append({
                "segment_id":  i,
                "start":       t_start,
                "end":         t_end,
                "text":        text,
                "emotion_tags":    emo_tags,
                "sentiment_tags":  sent_tags,
                "cognitive_tags":  cog_tags,
                "dialogue_tags":   dial_tags,
                "behavioral_tags": beh_tags,
                "visual_tags":     vis_tags,
                "acoustic_tags":   aco_tags,
                "all_tags":        all_tags,
                "augmented_line":  aug_line,
            })
            prev_seg = seg

        augmented_text = "\n\n".join(aug_lines)
        return augmented_text, records

    def process_text_only(self, segments: List[Dict]) -> Tuple[str, List[Dict]]:
        """
        Text-only mode: skip visual/acoustic, enrich transcript with
        NLP modules only (sentiment, cognition, dialogue).
        """
        aug_lines = []
        records   = []
        prev_seg  = None

        for i, seg in enumerate(segments):
            text = seg.get("text", "").strip()
            if not text:
                continue

            emo_tags  = self.emotion_tagger.tag(text, {})
            sent_tags = self.sentiment.analyze(text)
            cog_tags  = self.cog_detector.detect(text)
            dial_tags = self.dialogue.annotate(seg, prev_seg)
            beh_tags  = ["[Beh:TextOnly]"]

            all_tags  = emo_tags + sent_tags + cog_tags + dial_tags + beh_tags
            tag_str   = " ".join(all_tags)
            aug_line  = f"{tag_str}\nPatient: {text}"
            aug_lines.append(aug_line)

            records.append({
                "segment_id":      i,
                "text":            text,
                "emotion_tags":    emo_tags,
                "sentiment_tags":  sent_tags,
                "cognitive_tags":  cog_tags,
                "dialogue_tags":   dial_tags,
                "behavioral_tags": beh_tags,
                "all_tags":        all_tags,
                "augmented_line":  aug_line,
            })
            prev_seg = seg

        return "\n\n".join(aug_lines), records
