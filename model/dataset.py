"""
Dataset module — formats augmented transcripts into Llama-3 instruction tuples.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
try:
    from torch.utils.data import Dataset
except ImportError:
    class Dataset:
        pass
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def format_training_example(augmented_transcript: str,
                             rationale: str,
                             diagnosis: str,
                             phq8_score: int) -> Dict:
    """Format one training example in Llama-3 chat template."""
    user_content = (
        "Please assess the following augmented clinical interview transcript "
        "for depression screening:\n\n"
        f"{augmented_transcript}"
    )
    assistant_content = (
        f"<rationale>\n{rationale}\n</rationale>\n\n"
        f"<diagnosis>{diagnosis}</diagnosis>\n\n"
        f"<phq8_score>{phq8_score}</phq8_score>"
    )
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def build_prompt(augmented_transcript: str) -> str:
    """Build inference-time prompt string."""
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>\n"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"Please assess the following augmented clinical interview transcript "
        f"for depression screening:\n\n{augmented_transcript}<|eot_id|>\n"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )


class DepressionDataset(Dataset):
    """
    PyTorch dataset wrapping JSONL records of augmented transcripts.

    Each record:
    {
      "session_id": str,
      "augmented_transcript": str,
      "rationale": str,
      "diagnosis": "Depressed"|"Non-Depressed",
      "phq8_score": int,
      "phq8_binary": 0|1
    }
    """

    def __init__(self, data_path: str, tokenizer, max_length: int = 4096):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.records    = self._load(data_path)
        logger.info("Loaded %d records from %s", len(self.records), data_path)

    def _load(self, path: str) -> List[Dict]:
        records = []
        p = Path(path)
        if not p.exists():
            logger.warning("Dataset file not found: %s", path)
            return records
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning("Skipping malformed line: %s", e)
        return records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        example = format_training_example(
            augmented_transcript = rec["augmented_transcript"],
            rationale            = rec.get("rationale", ""),
            diagnosis            = rec.get("diagnosis", "Non-Depressed"),
            phq8_score           = rec.get("phq8_score", 0),
        )
        prompt = build_prompt(rec["augmented_transcript"])
        target = example["messages"][-1]["content"]
        full_text = prompt + target + "<|eot_id|>"

        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze()
        labels    = input_ids.clone()

        # Mask prompt tokens from loss
        prompt_len = len(self.tokenizer(prompt, return_tensors="pt")["input_ids"][0])
        labels[:prompt_len] = -100

        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": encoding["attention_mask"].squeeze()}


def create_sample_jsonl(output_path: str, n_samples: int = 10):
    """Generate synthetic training samples for testing."""
    import random
    rng = random.Random(42)

    samples_depressed = [
        ("nothing ever works, i feel hopeless", 16, "Depressed",
         "Patient shows persistent absolutist language ('nothing ever works') consistent with cognitive distortions "
         "characteristic of MDD. Vocal monotony and reduced facial expressivity indicate psychomotor slowing. "
         "PHQ-8 estimate in the moderately-severe range."),
        ("i can't sleep, i've lost interest in everything", 14, "Depressed",
         "Patient reports anhedonia and insomnia — cardinal DSM-5 MDD criteria. Combined with [Voice:Monotone] "
         "and [Facial:BluntedAffect], presentation is consistent with moderate depression."),
    ]
    samples_nd = [
        ("i've been a bit stressed lately but managing okay", 4, "Non-Depressed",
         "Patient acknowledges mild situational stress but reports adaptive coping. No significant behavioral markers. "
         "PHQ-8 estimate in the minimal range."),
        ("things have been pretty good overall", 2, "Non-Depressed",
         "Patient presents positive affect and no cognitive distortion markers. PHQ-8 estimate minimal."),
    ]

    records = []
    for i in range(n_samples):
        if rng.random() < 0.5:
            text, score, diag, rat = rng.choice(samples_depressed)
        else:
            text, score, diag, rat = rng.choice(samples_nd)
        records.append({
            "session_id": f"session_{i:03d}",
            "augmented_transcript": (
                f"[Emo:Sad] [Sent:Negative] [Cog:Absolutist] [Beh:PsychomotorSlowing] "
                f"[Voice:Monotone] [Facial:Frowning]\nPatient: {text}"
            ),
            "rationale": rat,
            "diagnosis": diag,
            "phq8_score": score,
            "phq8_binary": 1 if score >= 10 else 0,
        })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    logger.info("Created %d synthetic samples at %s", len(records), output_path)
    return output_path
