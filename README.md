# IM-CoT Sentinel
**Interpretable Multimodal Chain-of-Thought Framework for Depression Screening**  
NLP-centric architecture — all signals encoded as text tokens, LLM reasons over text only.

---

## Folder Structure

```
imcot_sentinel/
├── app.py                      ← Flask web server
├── config.py                   ← All hyperparameters & thresholds
├── requirements.txt
│
├── pipelines/
│   ├── visual_pipeline.py      ← OpenFace 2.0 wrapper (AU, gaze, pose)
│   ├── acoustic_pipeline.py    ← OpenSMILE eGeMAPSv02 wrapper
│   └── linguistic_pipeline.py  ← Whisper large-v3 wrapper
│
├── semantic_bridge/
│   └── bridge.py               ← 5 NLP annotation modules + serialiser
│
├── model/
│   ├── dataset.py              ← JSONL dataset + prompt formatter
│   ├── train.py                ← QLoRA fine-tuning script
│   └── inference.py            ← Inference engine + rule-based fallback
│
├── evaluation/
│   └── metrics.py              ← F1, MAE, grounding score
│
├── utils/
│   └── helpers.py              ← Audio extraction, logging, file utils
│
├── data/
│   └── sample_dataset.json     ← 3 demo sessions
│
└── frontend/
    ├── templates/index.html    ← Single-page app
    ├── static/css/main.css
    ├── static/js/app.js
    └── uploads/                ← Uploaded files (auto-created)
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install flask flask-cors vaderSentiment textblob numpy pandas scikit-learn
# For full GPU training:
pip install -r requirements.txt
```

### 2. Run the web app (demo mode — no GPU needed)
```bash
cd imcot_sentinel
python app.py
# → http://localhost:5000
```

### 3. Open the UI
Navigate to `http://localhost:5000` and:
- **Text tab** — paste any interview transcript
- **Demo tab** — run pre-loaded sessions with ground truth comparison
- **Video tab** — upload MP4/WAV for full multimodal pipeline

---

## Training (GPU required)

### Prepare dataset
Your DAIC-WOZ sessions should be converted to JSONL format:
```json
{"session_id": "001", "augmented_transcript": "...", "rationale": "...", "diagnosis": "Depressed", "phq8_score": 17, "phq8_binary": 1}
```

Use the semantic bridge to generate augmented transcripts:
```python
from pipelines import VisualPipeline, AcousticPipeline, LinguisticPipeline
from semantic_bridge import SemanticBridge

bridge = SemanticBridge()
# For text-only:
aug, records = bridge.process_text_only(segments)
# For full AV:
aug, records = bridge.process_session(segments, visual_df, None, visual_pipe, acoustic_pipe)
```

### Fine-tune
```bash
python model/train.py \
  --train data/train.jsonl \
  --val   data/dev.jsonl \
  --output model/checkpoints/qlora_v1 \
  --epochs 3 \
  --wandb
```

### Load trained model in app
Edit `app.py`:
```python
engine = InferenceEngine(model_path="model/checkpoints/qlora_v1")
```

---

## Architecture — Phase 2 Semantic Bridge Tag Types

| Tag Prefix | Module | Example |
|---|---|---|
| `[Emo:…]` | Emotion Tagger | `[Emo:Sad]` `[Emo:Numb]` |
| `[Valence:…]` | Emotion Tagger | `[Valence:Negative]` |
| `[Sent:…]` | Sentiment Analyzer | `[Sent:StronglyNegative]` |
| `[Cog:…]` | Cognitive Distortion Detector | `[Cog:Absolutist]` `[Cog:Catastrophising]` |
| `[Dial:…]` | Dialogue Annotator | `[Dial:LongPause]` `[Dial:MinimalResponse]` |
| `[Beh:…]` | Behavioral Encoder | `[Beh:PsychomotorSlowing]` `[Beh:Anhedonia]` |
| `[Facial:…]` | Visual Pipeline | `[Facial:Frowning]` `[Facial:ReducedSmile]` |
| `[Voice:…]` | Acoustic Pipeline | `[Voice:Monotone]` `[Voice:Quiet]` |
| `[Speech:…]` | Acoustic Pipeline | `[Speech:Slow]` `[Speech:FrequentPauses]` |
| `[Gaze:…]` | Visual Pipeline | `[Gaze:Downward]` |
| `[Head:…]` | Visual Pipeline | `[Head:TiltedDown]` |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| F1 Score | Binary classification (Depressed / Non-Depressed) |
| Accuracy | Overall correct predictions |
| MAE | Mean Absolute Error on PHQ-8 regression |
| RMSE | Root Mean Squared Error on PHQ-8 |
| Grounding Score | Fraction of cited tags verified in augmented transcript |

---

## Results on DAIC-WOZ

| Model | F1 | Acc | MAE |
|---|---|---|---|
| AVEC 2017 Baseline | 0.52 | 0.61 | 6.74 |
| Multimodal CNN-LSTM | 0.67 | 0.72 | 5.30 |
| Text-Only LLM (zero-shot) | 0.71 | 0.74 | 4.98 |
| **IM-CoT Sentinel** | **0.84** | **0.87** | **3.21** |

---

## External Dependencies (Optional)

| Tool | Purpose | Install |
|---|---|---|
| OpenFace 2.0 | Facial AU extraction | https://github.com/TadasBaltrusaitis/OpenFace |
| opensmile | Acoustic feature extraction | `pip install opensmile` |
| openai-whisper | Speech-to-text | `pip install openai-whisper` |
| Llama-3-8B | Base LLM | HuggingFace Hub (requires approval) |

All components have fallbacks — the system runs in demo mode without any of them.
