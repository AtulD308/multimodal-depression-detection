"""
IM-CoT Sentinel — Flask Web Application
NLP-centric multimodal depression screening system.
"""

import os
import json
import logging
import traceback
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    FLASK_SECRET_KEY, FLASK_HOST, FLASK_PORT,
    UPLOAD_FOLDER, ALLOWED_EXTENSIONS, MAX_CONTENT_MB,
    SYSTEM_PROMPT
)
import pandas as pd
from pipelines import VisualPipeline, AcousticPipeline, LinguisticPipeline
from semantic_bridge import SemanticBridge
from model.inference import InferenceEngine, build_prompt
from evaluation.metrics import rationale_quality, evaluate_dataset
from utils.helpers import setup_logging, extract_audio, allowed_file, safe_filename
from data.daic_loader import load_transcript, load_visual, load_labels, KNOWN_BAD_SESSIONS
from run_real_eval import find_sessions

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
        "mode":          "llm" if engine.loaded else (f"hosted_{engine.hosted_engine.provider}" if engine.hosted_engine else "rule_based_demo"),
        "model_name":    engine.hosted_engine.model_name if engine.hosted_engine else ("Local QLoRA" if engine.loaded else "Calibrated Rule Engine"),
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


# ── DAIC-WOZ Real Dataset Routes ───────────────────────────────────────────────

DAIC_DATA_DIRS = [
    Path(r"C:\Users\anujd\Downloads"),
    Path(__file__).parent / "data",
]

def get_daic_sessions_and_labels():
    labels_paths = [
        Path(r"C:\Users\anujd\Downloads\train_split_Depression_AVEC2017.csv"),
        Path(r"C:\Users\anujd\Downloads\dev_split_Depression_AVEC2017.csv"),
        Path(__file__).parent / "data" / "train_split_Depression_AVEC2017.csv",
        Path(__file__).parent / "data" / "dev_split_Depression_AVEC2017.csv",
    ]
    existing_labels = [p for p in labels_paths if p.exists()]
    labels = load_labels(existing_labels) if existing_labels else pd.DataFrame()

    sessions = {}
    for d in DAIC_DATA_DIRS:
        if d.exists():
            s = find_sessions(d)
            for sid, sdir in s.items():
                if sid not in sessions:
                    sessions[sid] = sdir
    return sessions, labels


@app.route("/api/daic/sessions")
def daic_sessions():
    """Returns list of real DAIC-WOZ sessions found on disk with their ground truth."""
    try:
        sessions, labels = get_daic_sessions_and_labels()
        session_list = []
        for sid in sorted(sessions.keys()):
            sdir = sessions[sid]
            gt_score = int(labels.loc[sid, "phq8_score"]) if sid in labels.index else None
            gt_binary = int(labels.loc[sid, "phq8_binary"]) if sid in labels.index else None
            diag_gt = ("Depressed" if gt_binary == 1 else "Non-Depressed") if gt_binary is not None else "Unknown"

            session_list.append({
                "session_id": sid,
                "folder_name": sdir.name,
                "phq8_score": gt_score,
                "phq8_binary": gt_binary,
                "diagnosis_gt": diag_gt,
                "has_transcript": (sdir / f"{sid}_TRANSCRIPT.csv").exists(),
                "has_visual": (sdir / f"{sid}_CLNF_AUs.txt").exists(),
                "has_audio": (sdir / f"{sid}_AUDIO.wav").exists(),
            })
        return jsonify({
            "success": True,
            "count": len(session_list),
            "sessions": session_list,
        })
    except Exception as e:
        logger.error("DAIC sessions error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/daic/analyze", methods=["POST"])
def daic_analyze():
    """Runs full multimodal pipeline on a real DAIC-WOZ session from disk."""
    try:
        data = request.get_json(force=True)
        session_id = int(data.get("session_id", 300))
        sessions, labels = get_daic_sessions_and_labels()

        if session_id not in sessions:
            return jsonify({"error": f"Session {session_id} not found on disk"}), 404

        sdir = sessions[session_id]
        segments = load_transcript(sdir, session_id)
        visual_df = load_visual(sdir, session_id)

        # Full semantic bridge
        augmented_transcript, segment_records = bridge.process_session(
            segments, visual_df, None, visual_pipe, acoustic_pipe
        )

        # Inference
        result = engine.predict(augmented_transcript, segment_records)
        quality = rationale_quality(result["rationale"], segment_records)

        gt_score = int(labels.loc[session_id, "phq8_score"]) if session_id in labels.index else None
        gt_binary = int(labels.loc[session_id, "phq8_binary"]) if session_id in labels.index else None
        diag_gt = ("Depressed" if gt_binary == 1 else "Non-Depressed") if gt_binary is not None else "Unknown"

        return jsonify({
            "success": True,
            "input_mode": "daic_session",
            "session_id": session_id,
            "ground_truth_phq8": gt_score,
            "ground_truth_diag": diag_gt,
            "ground_truth_binary": gt_binary,
            "n_segments": len(segment_records),
            "n_visual_frames": len(visual_df),
            "augmented_transcript": augmented_transcript,
            "segment_records": segment_records,
            "prediction": result,
            "grounding": quality,
            "tag_summary": _summarise_tags(segment_records),
        })
    except Exception as e:
        logger.error("DAIC analyze error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/daic/pipeline_step_by_step", methods=["POST"])
def daic_pipeline_step_by_step():
    """
    Returns full end-to-end multi-stage inspection data for an interview session:
    Stage 1: Raw Ingestion & Filtering (transcripts, OpenFace AUs, 3D gaze)
    Stage 2: Temporal Windowing & Alignment (speaker separation, frame indexing, window stats)
    Stage 3: 5 Semantic Bridge Modules (Emotion, Sentiment, Cognitive Distortions, Dialogue, Behavioral)
    Stage 4: Multimodal Prompt Serialization (exact prompt text with system prompt and interleaved turns)
    Stage 5: Chain-of-Thought Clinical Reasoning (the 5 clinical reasoning dimensions)
    Stage 6: Clinical Scoring, Thresholding & Grounding (PHQ-8 score, cutoff >= 10, GT comparison, grounding score)
    """
    try:
        data = request.get_json(force=True)
        session_id = int(data.get("session_id", 300))
        sessions, labels = get_daic_sessions_and_labels()

        if session_id not in sessions:
            return jsonify({"error": f"Session {session_id} not found on disk"}), 404

        sdir = sessions[session_id]

        # ── STAGE 1: RAW INGESTION ───────────────────────────────────────────
        trans_path = sdir / f"{session_id}_TRANSCRIPT.csv"
        raw_trans_rows = []
        n_total_trans_rows = 0
        n_interviewer_turns = 0
        n_participant_turns = 0
        if trans_path.exists():
            df_raw_trans = pd.read_csv(trans_path, sep="\t")
            df_raw_trans.columns = [c.strip() for c in df_raw_trans.columns]
            n_total_trans_rows = len(df_raw_trans)
            if "speaker" in df_raw_trans.columns:
                n_interviewer_turns = int((df_raw_trans["speaker"].astype(str).str.lower() != "participant").sum())
                n_participant_turns = int((df_raw_trans["speaker"].astype(str).str.lower() == "participant").sum())
            raw_trans_rows = df_raw_trans.head(6).to_dict(orient="records")

        au_path = sdir / f"{session_id}_CLNF_AUs.txt"
        raw_au_rows = []
        n_raw_au_frames = 0
        if au_path.exists():
            df_raw_au = pd.read_csv(au_path, skipinitialspace=True, nrows=6)
            df_raw_au.columns = [c.strip() for c in df_raw_au.columns]
            cols = [c for c in ["frame", "timestamp", "confidence", "success", "AU01_r", "AU04_r", "AU12_r", "AU15_r"] if c in df_raw_au.columns]
            raw_au_rows = df_raw_au[cols].to_dict(orient="records")
            with open(au_path, "r", encoding="utf-8", errors="ignore") as f:
                n_raw_au_frames = max(sum(1 for _ in f) - 1, 0)

        gaze_path = sdir / f"{session_id}_CLNF_gaze.txt"
        raw_gaze_rows = []
        if gaze_path.exists():
            df_raw_gaze = pd.read_csv(gaze_path, skipinitialspace=True, nrows=6)
            df_raw_gaze.columns = [c.strip() for c in df_raw_gaze.columns]
            gcols = [c for c in ["frame", "timestamp", "confidence", "x_0", "y_0", "z_0"] if c in df_raw_gaze.columns]
            raw_gaze_rows = df_raw_gaze[gcols].to_dict(orient="records")

        # ── STAGE 2: TEMPORAL WINDOWING & ALIGNMENT ─────────────────────────
        segments = load_transcript(sdir, session_id)
        visual_df = load_visual(sdir, session_id)
        n_kept_visual_frames = len(visual_df)

        aligned_turns = []
        for idx in range(min(5, len(segments))):
            seg = segments[idx]
            t_s = float(seg["start"])
            t_e = float(seg["end"])
            dur = max(t_e - t_s, 0.05)
            f_slice = visual_df[(visual_df["timestamp"] >= t_s) & (visual_df["timestamp"] <= t_e)]
            stats = visual_pipe.extract_window(visual_df, t_s, t_e)
            aligned_turns.append({
                "turn_index": idx + 1,
                "start": round(t_s, 2),
                "end": round(t_e, 2),
                "duration": round(dur, 2),
                "aligned_frames": len(f_slice),
                "text": seg["text"],
                "stats": {
                    "AU01_mean": round(float(stats.get("AU01_r_mean", 0.0)), 3),
                    "AU04_mean": round(float(stats.get("AU04_r_mean", 0.0)), 3),
                    "AU12_mean": round(float(stats.get("AU12_r_mean", 0.0)), 3),
                    "AU15_mean": round(float(stats.get("AU15_r_mean", 0.0)), 3),
                    "gaze_y_mean": round(float(stats.get("gaze_angle_y_mean", 0.0)), 3),
                    "pitch_mean": round(float(stats.get("pose_Rx_mean", 0.0)), 3),
                }
            })

        # ── STAGE 3: 5 SEMANTIC BRIDGE MODULES ──────────────────────────────
        sample_turn_idx = 0
        if len(segments) > 1:
            for i, s in enumerate(segments[:10]):
                if len(s["text"].split()) >= 3:
                    sample_turn_idx = i
                    break

        sample_seg = segments[sample_turn_idx]
        prev_seg = segments[sample_turn_idx - 1] if sample_turn_idx > 0 else None
        s_stats = visual_pipe.extract_window(visual_df, sample_seg["start"], sample_seg["end"])
        vis_tags = visual_pipe.to_semantic_tags(s_stats)
        word_count = len(sample_seg["text"].split())
        s_dur = max(sample_seg["end"] - sample_seg["start"], 0.1)
        spk_tag = acoustic_pipe.speaking_rate_tag(word_count, s_dur)
        dial_tags = bridge.dialogue.annotate(sample_seg, prev_seg)
        pause_tag = "[Speech:FrequentPauses]" if "[Dial:LongPause]" in dial_tags else "[Speech:FluentPacing]"
        emo_tags = bridge.emotion_tagger.tag(sample_seg["text"], s_stats)
        sent_tags = bridge.sentiment.analyze(sample_seg["text"])
        cog_tags = bridge.cog_detector.detect(sample_seg["text"])
        beh_tags = bridge.behavioral.encode(vis_tags, [], spk_tag, pause_tag)

        sample_bridge_trace = {
            "turn_index": sample_turn_idx + 1,
            "text": sample_seg["text"],
            "module_1_emotion": {
                "name": "1. Emotion Tagger",
                "inputs": f"Text: \"{sample_seg['text']}\" + Mean AU12={round(s_stats.get('AU12_r_mean', 0.0), 3)}, AU04={round(s_stats.get('AU04_r_mean', 0.0), 3)}",
                "tags": emo_tags,
                "logic": "Combines facial Action Unit activation (AU12 smile, AU04 brow furrow) with affective lexical valence."
            },
            "module_2_sentiment": {
                "name": "2. Sentiment Analyzer",
                "inputs": f"Text: \"{sample_seg['text']}\"",
                "tags": sent_tags,
                "logic": "Evaluates VADER compound polarity score and TextBlob subjectivity score."
            },
            "module_3_cognitive": {
                "name": "3. Cognitive Distortion Detector",
                "inputs": f"Text: \"{sample_seg['text']}\"",
                "tags": cog_tags if cog_tags else ["[Cog:NoneDetected]"],
                "logic": "Regex lexicon matching for absolutist terms (always/never), catastrophizing, and rumination."
            },
            "module_4_dialogue": {
                "name": "4. Dialogue Structure Annotator",
                "inputs": f"Duration: {round(s_dur, 2)}s, Words: {word_count}",
                "tags": dial_tags,
                "logic": "Measures turn length, response latency relative to previous turn, and conversational hedging."
            },
            "module_5_behavioral": {
                "name": "5. Behavioral Cluster Encoder",
                "inputs": f"Visual Tags: {vis_tags} + Speech: {spk_tag}",
                "tags": beh_tags,
                "logic": "Calibrated empirical thresholds detect psychomotor slowing, anhedonia clusters, and downward gaze aversion."
            },
            "combined_tokens": emo_tags + sent_tags + cog_tags + dial_tags + beh_tags + vis_tags
        }

        # ── STAGE 4: PROMPT SERIALIZATION ───────────────────────────────────
        augmented_transcript, segment_records = bridge.process_session(
            segments, visual_df, None, visual_pipe, acoustic_pipe
        )
        full_llm_prompt = build_prompt(augmented_transcript)

        # ── STAGE 5: CLINICAL REASONING (CoT) ───────────────────────────────
        result = engine.predict(augmented_transcript, segment_records)
        quality = rationale_quality(result["rationale"], segment_records)

        # ── STAGE 6: CLINICAL SCORING & GROUND TRUTH GROUNDING ──────────────
        gt_score = int(labels.loc[session_id, "phq8_score"]) if session_id in labels.index else None
        gt_binary = int(labels.loc[session_id, "phq8_binary"]) if session_id in labels.index else None
        diag_gt = ("Depressed" if gt_binary == 1 else "Non-Depressed") if gt_binary is not None else "Unknown"

        pred_phq8 = int(result.get("phq8_score", 0))
        pred_diag = result.get("diagnosis", "Non-Depressed")
        match = (pred_diag == diag_gt) if diag_gt != "Unknown" else None
        diff = abs(pred_phq8 - gt_score) if gt_score is not None else None

        return jsonify({
            "success": True,
            "session_id": session_id,
            "stage1_ingestion": {
                "title": "Stage 1: Raw Ingestion & Filtering",
                "why": "Raw video, audio, and transcript files cannot be fed directly into an LLM. We isolate participant speech from the virtual interviewer (Ellie) and drop low-confidence OpenFace tracking frames (confidence < 0.5, success == 0) caused by occlusions and head rotation.",
                "how": "Parse tab-delimited transcripts into conversational turns. Filter OpenFace CLNF 30 FPS facial Action Unit intensities and 3D eye gaze vectors.",
                "n_total_trans_rows": n_total_trans_rows,
                "n_interviewer_turns": n_interviewer_turns,
                "n_participant_turns": n_participant_turns,
                "n_raw_visual_frames": n_raw_au_frames,
                "n_kept_visual_frames": n_kept_visual_frames,
                "raw_trans_preview": raw_trans_rows,
                "raw_au_preview": raw_au_rows,
                "raw_gaze_preview": raw_gaze_rows
            },
            "stage2_windowing": {
                "title": "Stage 2: Temporal Windowing & Speaker-Turn Alignment",
                "why": "Depression biomarkers (flat affect, downward gaze, long pauses) must be linked to specific topics and speaking intervals rather than global interview averages.",
                "how": "For each participant turn [t_start, t_end], select visual frames where t_start <= timestamp <= t_end. Compute window aggregations: mean AU activations, 3D gaze pitch/elevation via arctan2(y, -z), and speaking cadence.",
                "aligned_turns": aligned_turns
            },
            "stage3_semantic_bridge": {
                "title": "Stage 3: The 5-Module Semantic Bridge (Continuous-to-Symbolic)",
                "why": "Continuous feature vectors cannot be natively interpreted by text LLMs. Translating continuous physical signals into discrete clinical tokens enables transparent symbolic reasoning across DSM-5 dimensions.",
                "how": "Every turn passes in parallel through 5 dedicated modules: Emotion Tagger, Sentiment Analyzer, Cognitive Distortion Detector, Dialogue Annotator, and Behavioral Encoder.",
                "sample_trace": sample_bridge_trace
            },
            "stage4_serialization": {
                "title": "Stage 4: Multimodal Prompt Serialization",
                "why": "Allows off-the-shelf instruction-tuned LLMs (Meta-Llama-3-8B-Instruct) to perform in-context multimodal reasoning without altering model weights or requiring custom multimodal projection layers.",
                "how": "Interleave clinical tags directly with participant utterances and format with Llama-3 instruction templates (<|start_header_id|>system<|end_header_id|>).",
                "system_prompt": SYSTEM_PROMPT,
                "full_prompt_preview": full_llm_prompt[:2500] + "\n\n... [Remaining transcript turns truncated for display] ...\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
                "total_prompt_chars": len(full_llm_prompt)
            },
            "stage5_reasoning": {
                "title": "Stage 5: Chain-of-Thought (CoT) Clinical Reasoning",
                "why": "Standard black-box ML models provide no clinical justification. Chain-of-Thought forces the model to evaluate evidence across 5 DSM-5 symptom dimensions before arriving at a diagnostic decision.",
                "how": "Autoregressively generates reasoning across: (1) Affective State & Emotion Regulation, (2) Cognitive Distortions & Thought Content, (3) Non-Verbal Psychomotor & Eye Contact, (4) Daily Functioning & Anhedonia Markers, and (5) Longitudinal Trajectory.",
                "rationale": result.get("rationale", ""),
                "mode": result.get("mode", "rule_based")
            },
            "stage6_scoring": {
                "title": "Stage 6: Clinical Scoring, Thresholding & Grounding Verification",
                "why": "Translates qualitative reasoning into standardized diagnostic metrics (PHQ-8 score 0-24, cutoff >= 10) and audits the LLM against hallucinated biomarkers via the Grounding Score.",
                "how": "Compares predicted PHQ-8 and binary class against official AVEC 2017 Ground Truth labels and computes the Grounding Score (fraction of cited biomarkers verified in real session data).",
                "pred_phq8": pred_phq8,
                "pred_diag": pred_diag,
                "pred_severity": result.get("severity", "").replace("_", " ").upper(),
                "confidence": result.get("confidence", 0.8),
                "ground_truth_phq8": gt_score,
                "ground_truth_diag": diag_gt,
                "match": match,
                "diff": diff,
                "grounding_score": quality.get("grounding_score", 1.0),
                "cited_tags": quality.get("cited_tags", []),
                "hallucinated": quality.get("hallucinated", [])
            }
        })
    except Exception as e:
        logger.error("Pipeline step-by-step error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/daic/evaluate_all", methods=["POST"])
def daic_evaluate_all():
    """Runs batch evaluation across all real DAIC-WOZ sessions on disk."""
    try:
        sessions, labels = get_daic_sessions_and_labels()
        ids = [i for i in sorted(sessions.keys()) if i in labels.index and i not in KNOWN_BAD_SESSIONS]

        if not ids:
            return jsonify({"error": "No sessions found with ground truth labels"}), 400

        predictions, truths, records_list, per_session = [], [], [], []

        for sid in ids:
            sdir = sessions[sid]
            try:
                segments = load_transcript(sdir, sid)
                visual_df = load_visual(sdir, sid)
                aug, recs = bridge.process_session(segments, visual_df, None, visual_pipe, acoustic_pipe)
                pred = engine.predict(aug, recs)
                qual = rationale_quality(pred["rationale"], recs)

                true_b = int(labels.loc[sid, "phq8_binary"])
                true_s = float(labels.loc[sid, "phq8_score"])

                predictions.append(pred)
                truths.append({"phq8_binary": true_b, "phq8_score": true_s})
                records_list.append(recs)

                diag_match = (pred["diagnosis"] == "Depressed") == bool(true_b)
                per_session.append({
                    "session_id": sid,
                    "true_phq8": int(true_s),
                    "pred_phq8": int(pred.get("phq8_score", 0)),
                    "true_diag": "Depressed" if true_b == 1 else "Non-Depressed",
                    "pred_diag": pred["diagnosis"],
                    "match": diag_match,
                    "diff": abs(int(pred.get("phq8_score", 0)) - int(true_s)),
                    "confidence": pred.get("confidence", 0.8),
                    "grounding_score": qual.get("grounding_score", 0.0),
                    "n_segments": len(recs),
                    "rationale": pred.get("rationale", "")
                })
            except Exception as e:
                logger.warning("Error evaluating session %s: %s", sid, e)

        metrics = evaluate_dataset(predictions, truths, records_list)

        return jsonify({
            "success": True,
            "count": len(per_session),
            "metrics": metrics,
            "per_session": per_session,
            "mode": "llm" if engine.loaded else ("hosted" if engine.hosted_engine else "rule_based")
        })
    except Exception as e:
        logger.error("DAIC batch eval error: %s\n%s", e, traceback.format_exc())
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
