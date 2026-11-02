"""
IM-CoT Sentinel — Central Configuration
NLP-centric multimodal depression detection system
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model" / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

for d in [DATA_DIR, MODEL_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Model ─────────────────────────────────────────────────────────────────────
BASE_MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"
FALLBACK_MODEL  = "microsoft/phi-2"          # used when Llama weights unavailable
MAX_SEQ_LEN     = 4096

# ── QLoRA ─────────────────────────────────────────────────────────────────────
LORA_RANK       = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# ── Training ──────────────────────────────────────────────────────────────────
TRAIN_EPOCHS        = 3
BATCH_SIZE          = 2
GRAD_ACCUM_STEPS    = 4
LEARNING_RATE       = 2e-4
WARMUP_RATIO        = 0.05
LR_SCHEDULER        = "cosine"
MAX_GRAD_NORM       = 1.0
SAVE_STEPS          = 50
LOGGING_STEPS       = 10

# ── Whisper ───────────────────────────────────────────────────────────────────
WHISPER_MODEL = "large-v3"
WHISPER_LANGUAGE = "en"

# ── Acoustic thresholds (eGeMAPSv02) ─────────────────────────────────────────
ACOUSTIC_THRESHOLDS = {
    "F0_std_low":     0.10,   # below → Monotone
    "jitter_high":    0.03,   # above → Jittery
    "shimmer_high":   0.05,   # above → Shimmer instability
    "loudness_low":   0.40,   # below → Quiet
    "HNR_low":        10.0,   # below → Noisy voice
    "speaking_rate_low": 100, # WPM below → Slow speech
    "pause_ratio_high": 0.40, # above → Frequent pauses
}

# ── Visual thresholds (calibrated against real DAIC-WOZ sessions) ─────────────
VISUAL_THRESHOLDS = {
    "AU04_frown":         1.10,  # ~80th percentile (brow furrowing)
    "AU12_smile_low":     0.05,  # ~15th percentile (avoids false anhedonia)
    "AU15_lip_dep":       0.25,  # ~80th percentile (lip corner depression)
    "AU06_cheek_raise":   0.30,  # ~80th percentile (cheek raise)
    "AU01_inner_brow":    1.15,  # ~80th percentile (inner brow raise)
    "gaze_down":          0.15,  # calibrated vertical downward gaze
    "head_pitch_down":   -0.05,  # downward head pitch
    "blink_rate_high":    30,    # blinks/min
}

# ── Cognitive distortion lexicon ─────────────────────────────────────────────
ABSOLUTIST_LEXICON = {
    "always", "never", "nobody", "everybody", "nothing",
    "everything", "completely", "totally", "utterly", "forever",
    "impossible", "worthless", "useless", "hopeless", "failure",
    "no one", "every time", "all the time", "not once"
}

NEGATION_PATTERNS  = ["can't", "won't", "don't", "isn't", "aren't", "wasn't"]
RUMINATION_MARKERS = ["keep thinking", "can't stop", "over and over", "stuck on"]

# ── Emotion categories ────────────────────────────────────────────────────────
EMOTION_LABELS = ["neutral", "sad", "anxious", "angry", "fearful", "disgusted", "surprised", "happy"]

# ── PHQ-8 threshold ───────────────────────────────────────────────────────────
PHQ8_DEPRESSION_THRESHOLD = 10
PHQ8_SEVERITY = {
    (0,  4):  "minimal",
    (5,  9):  "mild",
    (10, 14): "moderate",
    (15, 19): "moderately_severe",
    (20, 24): "severe"
}

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a clinical AI assistant specialised in behavioural depression screening. \
You receive augmented interview transcripts where natural-language semantic tags have been \
prepended to each patient utterance segment. These tags encode visual, acoustic, and linguistic \
signals (e.g. [Facial:Frowning], [Voice:Monotone], [Emo:Sad], [Cog:Absolutist], [Dial:LongPause]). \
Your task is to reason carefully over the full sequence of multimodal evidence and produce a \
structured three-part output:
1. <rationale> — A clinical chain-of-thought reasoning trace citing specific observed biomarkers and mapping them to DSM-5 symptom domains.
2. <diagnosis> — Binary label: Depressed or Non-Depressed.
3. <phq8_score> — An integer PHQ-8 severity estimate in the range 0–24.
Always ground your rationale in the tags present in the transcript. Do not hallucinate evidence."""

# ── Flask ─────────────────────────────────────────────────────────────────────
FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "imcot-sentinel-dev-key-2024")
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
UPLOAD_FOLDER = BASE_DIR / "frontend" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"mp4", "wav", "mp3", "mov", "txt"}
MAX_CONTENT_MB = 500
