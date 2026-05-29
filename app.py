"""
IM-CoT Sentinel — Flask Web Application
NLP-centric multimodal depression screening system.
"""

import os
import json
import logging
import traceback
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    FLASK_SECRET_KEY, FLASK_HOST, FLASK_PORT,
    UPLOAD_FOLDER, ALLOWED_EXTENSIONS, MAX_CONTENT_MB
)
from pipelines import VisualPipeline, AcousticPipeline, LinguisticPipeline
from semantic_bridge import SemanticBridge
from model import InferenceEngine
from evaluation.metrics import rationale_quality
from utils.helpers import setup_logging, extract_audio, allowed_file, safe_filename

setup_logging("INFO")
logger = logging.getLogger(__name__)

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__,
            template_folder="frontend/templates",
            static_folder="frontend/static")
app.secret_key = FLASK_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_MB * 1024 * 1024
CORS(app)

# ── Pipeline singletons ────────────────────────────────────────────────────────
visual_pipe   = VisualPipeline()
acoustic_pipe = AcousticPipeline()
linguistic_pipe = LinguisticPipeline()
bridge        = SemanticBridge()
engine        = InferenceEngine(model_path=None)   # rule-based demo mode


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "status":        "ok",
        "model_loaded":  engine.loaded,
        "openface":      visual_pipe.available,
        "whisper":       linguistic_pipe.model is not None,
        "opensmile":     acoustic_pipe.smile is not None,
        "mode":          "llm" if engine.loaded else "rule_based_demo",
    })


@app.route("/api/analyze/text", methods=["POST"])
def analyze_text():
    """Text-only analysis endpoint — no file upload required."""
    try:
        data   = request.get_json(force=True)
        text   = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Segment the text
        segments = linguistic_pipe.transcribe_text(text)

        # NLP-only semantic bridge
        augmented_transcript, segment_records = bridge.process_text_only(segments)

        # Inference
        result = engine.predict(augmented_transcript, segment_records)

        # Grounding quality
        quality = rationale_quality(result["rationale"], segment_records)

        return jsonify({
            "success":            True,
            "input_mode":         "text",
            "augmented_transcript": augmented_transcript,
            "segment_records":    segment_records,
            "prediction":         result,
            "grounding":          quality,
            "tag_summary":        _summarise_tags(segment_records),
        })

    except Exception as e:
        logger.error("Text analysis error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/analyze/video", methods=["POST"])
def analyze_video():
    """Full multimodal analysis from uploaded video / audio file."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        f = request.files["file"]
        if f.filename == "":
            return jsonify({"error": "No file selected"}), 400
        if not allowed_file(f.filename, ALLOWED_EXTENSIONS):
            return jsonify({"error": f"Unsupported file type. Allowed: {ALLOWED_EXTENSIONS}"}), 400

        filename = safe_filename(secure_filename(f.filename))
        save_path = UPLOAD_FOLDER / filename
        f.save(str(save_path))
        logger.info("File saved: %s", save_path)

        # Extract audio if video
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext in {"mp4", "mov", "avi", "mkv"}:
            audio_path = extract_audio(str(save_path), str(UPLOAD_FOLDER))
        else:
            audio_path = str(save_path)

        # ── Feature extraction ────────────────────────────────────────────────
        visual_df = visual_pipe.process(str(save_path))
        segments  = linguistic_pipe.transcribe(audio_path)

        # ── Full Semantic Bridge ──────────────────────────────────────────────
        augmented_transcript, segment_records = bridge.process_session(
            segments, visual_df, None,
            visual_pipe, acoustic_pipe
        )

        # ── Inference ─────────────────────────────────────────────────────────
        result  = engine.predict(augmented_transcript, segment_records)
        quality = rationale_quality(result["rationale"], segment_records)

        return jsonify({
            "success":              True,
            "input_mode":           "video",
            "filename":             filename,
            "n_segments":           len(segment_records),
            "augmented_transcript": augmented_transcript,
            "segment_records":      segment_records,
            "prediction":           result,
            "grounding":            quality,
            "tag_summary":          _summarise_tags(segment_records),
        })

    except Exception as e:
        logger.error("Video analysis error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/analyze/demo", methods=["POST"])
def analyze_demo():
    """Run analysis on a built-in demo session."""
    try:
        data = request.get_json(force=True)
        session_idx = int(data.get("session_idx", 0))

        demo_path = Path(__file__).parent / "data" / "sample_dataset.json"
        with open(demo_path) as f:
            demos = json.load(f)

        session = demos[session_idx % len(demos)]
        segments = session["segments"]

        # Text-only bridge for demo
        augmented_transcript, segment_records = bridge.process_text_only(segments)

        # Inference
        result  = engine.predict(augmented_transcript, segment_records)
        quality = rationale_quality(result["rationale"], segment_records)

        return jsonify({
            "success":              True,
            "input_mode":           "demo",
            "session_id":           session["session_id"],
            "ground_truth_phq8":    session["phq8_score"],
            "ground_truth_diag":    session["diagnosis_gt"],
            "augmented_transcript": augmented_transcript,
            "segment_records":      segment_records,
            "prediction":           result,
            "grounding":            quality,
            "tag_summary":          _summarise_tags(segment_records),
            "notes":                session.get("notes", ""),
        })

    except Exception as e:
        logger.error("Demo error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/tag_legend")
def tag_legend():
    """Return a description of all tag types."""
    return jsonify({
        "emotion":    {"prefix": "Emo",  "desc": "Discrete emotion label derived from text + AU signals"},
        "valence":    {"prefix": "Valence", "desc": "Positive / Negative / Neutral affective tone"},
        "sentiment":  {"prefix": "Sent", "desc": "Sentiment polarity and subjectivity score"},
        "cognitive":  {"prefix": "Cog",  "desc": "Cognitive distortion type (absolutist, catastrophising, etc.)"},
        "dialogue":   {"prefix": "Dial", "desc": "Turn-taking structure, pause duration, response type"},
        "behavioral": {"prefix": "Beh",  "desc": "Psychomotor and affective behavioral cluster"},
        "facial":     {"prefix": "Facial", "desc": "OpenFace Action Unit derived facial expression tags"},
        "voice":      {"prefix": "Voice", "desc": "OpenSMILE acoustic parameter tags"},
        "speech":     {"prefix": "Speech", "desc": "Speaking rate and pause rhythm"},
        "gaze":       {"prefix": "Gaze",  "desc": "Eye gaze direction from OpenFace"},
        "head":       {"prefix": "Head",  "desc": "Head pose rotation from OpenFace"},
    })


# ── Helpers ────────────────────────────────────────────────────────────────────

def _summarise_tags(records):
    """Count tag occurrences across all segments."""
    from collections import Counter
    all_tags = []
    for r in records:
        all_tags.extend(r.get("all_tags", []))
    counter = Counter(all_tags)
    return [{"tag": t, "count": c} for t, c in counter.most_common(20)]


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logger.info("Starting IM-CoT Sentinel on http://%s:%s", FLASK_HOST, FLASK_PORT)
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=True, threaded=True)
