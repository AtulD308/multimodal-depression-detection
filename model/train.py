"""
QLoRA Fine-Tuning Pipeline for IM-CoT Sentinel
Trains Llama-3-8B-Instruct with structured CoT supervision.
"""

import os
import json
import logging
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    BASE_MODEL_NAME, FALLBACK_MODEL, MODEL_DIR,
    LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES,
    TRAIN_EPOCHS, BATCH_SIZE, GRAD_ACCUM_STEPS, LEARNING_RATE,
    WARMUP_RATIO, LR_SCHEDULER, MAX_GRAD_NORM, SAVE_STEPS,
    LOGGING_STEPS, MAX_SEQ_LEN
)
from model.dataset import DepressionDataset, create_sample_jsonl

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
logger = logging.getLogger(__name__)


def load_model_and_tokenizer(model_name: str = None, use_4bit: bool = True):
    """Load base model with optional 4-bit quantization."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch

        model_name = model_name or BASE_MODEL_NAME
        logger.info("Loading model: %s", model_name)

        bnb_config = None
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if not use_4bit else None,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.pad_token     = tokenizer.eos_token
        tokenizer.padding_side  = "right"
        return model, tokenizer

    except Exception as e:
        logger.error("Failed to load %s: %s — trying fallback.", model_name, e)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model     = AutoModelForCausalLM.from_pretrained(FALLBACK_MODEL)
            tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL)
            tokenizer.pad_token = tokenizer.eos_token
            return model, tokenizer
        except Exception as e2:
            raise RuntimeError(f"Could not load any model: {e2}") from e2


def apply_lora(model):
    """Attach LoRA adapters to all linear projection layers."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r               = LORA_RANK,
        lora_alpha      = LORA_ALPHA,
        lora_dropout    = LORA_DROPOUT,
        target_modules  = LORA_TARGET_MODULES,
        bias            = "none",
        task_type       = "CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def train(
    train_path: str,
    val_path:   str = None,
    output_dir: str = None,
    epochs:     int = TRAIN_EPOCHS,
    use_wandb:  bool = False,
):
    """Full QLoRA fine-tuning loop."""
    from transformers import TrainingArguments
    from trl import SFTTrainer
    import torch

    output_dir = output_dir or str(MODEL_DIR / "qlora_checkpoint")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer()
    model = apply_lora(model)

    train_dataset = DepressionDataset(train_path, tokenizer, max_length=MAX_SEQ_LEN)
    eval_dataset  = DepressionDataset(val_path,   tokenizer, max_length=MAX_SEQ_LEN) if val_path else None

    training_args = TrainingArguments(
        output_dir              = output_dir,
        num_train_epochs        = epochs,
        per_device_train_batch_size  = BATCH_SIZE,
        gradient_accumulation_steps  = GRAD_ACCUM_STEPS,
        learning_rate           = LEARNING_RATE,
        warmup_ratio            = WARMUP_RATIO,
        lr_scheduler_type       = LR_SCHEDULER,
        max_grad_norm           = MAX_GRAD_NORM,
        save_steps              = SAVE_STEPS,
        logging_steps           = LOGGING_STEPS,
        evaluation_strategy     = "epoch" if eval_dataset else "no",
        bf16                    = torch.cuda.is_available(),
        fp16                    = False,
        optim                   = "adamw_8bit",
        report_to               = "wandb" if use_wandb else "none",
        dataloader_num_workers  = 0,
        remove_unused_columns   = False,
    )

    trainer = SFTTrainer(
        model           = model,
        tokenizer       = tokenizer,
        args            = training_args,
        train_dataset   = train_dataset,
        eval_dataset    = eval_dataset,
        dataset_text_field = None,
        max_seq_length  = MAX_SEQ_LEN,
    )

    logger.info("Starting training...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Model saved to %s", output_dir)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IM-CoT Sentinel QLoRA training")
    parser.add_argument("--train",   required=True,  help="Path to training JSONL")
    parser.add_argument("--val",     default=None,   help="Path to validation JSONL")
    parser.add_argument("--output",  default=None,   help="Checkpoint output directory")
    parser.add_argument("--epochs",  type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--wandb",   action="store_true")
    parser.add_argument("--demo",    action="store_true",
                        help="Generate synthetic data and run demo training")
    args = parser.parse_args()

    if args.demo:
        logger.info("Demo mode: generating synthetic dataset...")
        train_path = str(Path("data") / "synthetic_train.jsonl")
        val_path   = str(Path("data") / "synthetic_val.jsonl")
        create_sample_jsonl(train_path, n_samples=20)
        create_sample_jsonl(val_path,   n_samples=5)
        args.train = train_path
        args.val   = val_path

    train(args.train, args.val, args.output, args.epochs, args.wandb)
