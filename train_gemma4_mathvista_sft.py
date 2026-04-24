"""
Fine-tune Gemma 4 E4B-it on AI4Math/MathVista testmini split using SFT.

Reference implementation: TRL SFT docs (VLM section) + trl-lib/llava-instruct-mix format
Model: google/gemma-4-E4B-it (~4B effective params, VLM)
Dataset: AI4Math/MathVista testmini split (1000 samples)
Method: SFT with LoRA (vision-language model)
"""

import os
import torch
import trackio
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig

# ──────────────────────────────────────────────
# Trackio monitoring
# ──────────────────────────────────────────────
trackio.init(project="gemma4-mathvista-sft", name="run-1")

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
MODEL_NAME = "google/gemma-4-E4B-it"
DATASET_NAME = "AI4Math/MathVista"
OUTPUT_DIR = "gemma4-mathvista-sft-output"
HUB_MODEL_ID = "szaher/gemma4-mathvista-sft"

# ──────────────────────────────────────────────
# Load and prepare dataset
# ──────────────────────────────────────────────
print("Loading dataset...")
dataset = load_dataset(DATASET_NAME, split="testmini")
print(f"Dataset size: {len(dataset)}")
print(f"Columns: {dataset.column_names}")
print(f"Sample question: {dataset[0]['question'][:100]}...")
print(f"Sample answer: {dataset[0]['answer']}")
print(f"Sample query: {dataset[0]['query'][:200]}...")

SYSTEM_PROMPT = (
    "You are a helpful math assistant. You analyze images and solve math problems step by step. "
    "Provide clear reasoning and give the final answer."
)


def make_conversation(example):
    """
    Convert MathVista format to conversational prompt-completion format for VLM SFT.
    
    TRL VLM format expects:
    - prompt: list of messages with content as list of dicts (type: image/text)
    - completion: list of assistant messages
    - images: list of PIL images (or image: single PIL image)
    """
    # Build the user message content with image + text
    user_content = [
        {"type": "image"},
        {"type": "text", "text": example["query"]},
    ]

    # Build the answer - include choices context for multiple choice
    answer = str(example["answer"])
    if example["choices"] and len(example["choices"]) > 0:
        answer_text = f"The answer is {answer}."
    elif example["question_type"] == "free_form":
        answer_text = f"The answer is {answer}."
    else:
        answer_text = f"The answer is {answer}."

    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    completion = [
        {"role": "assistant", "content": answer_text},
    ]

    return {
        "prompt": prompt,
        "completion": completion,
    }


print("Converting dataset to conversational VLM format...")
dataset = dataset.map(make_conversation)

# Rename decoded_image -> image (TRL expects 'image' or 'images' column)
dataset = dataset.rename_column("decoded_image", "image")

# Convert images to RGB (some might be RGBA/grayscale/palette)
def convert_to_rgb(example):
    img = example["image"]
    if img is not None and img.mode != "RGB":
        img = img.convert("RGB")
    example["image"] = img
    return example

print("Converting images to RGB...")
dataset = dataset.map(convert_to_rgb)

# Filter out None images
original_len = len(dataset)
dataset = dataset.filter(lambda x: x["image"] is not None)
print(f"After filtering None images: {len(dataset)} (from {original_len})")

# Print a sample to verify format
print(f"\nSample prompt: {dataset[0]['prompt']}")
print(f"Sample completion: {dataset[0]['completion']}")
print(f"Sample image size: {dataset[0]['image'].size}")
print(f"Sample image mode: {dataset[0]['image'].mode}")

# ──────────────────────────────────────────────
# LoRA config
# ──────────────────────────────────────────────
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

# ──────────────────────────────────────────────
# Training config
# ──────────────────────────────────────────────
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    hub_model_id=HUB_MODEL_ID,
    push_to_hub=True,

    # Training hyperparameters
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    weight_decay=0.01,

    # VLM: don't truncate (could remove image tokens)
    max_length=None,

    # bf16
    bf16=True,

    # Logging
    logging_strategy="steps",
    logging_steps=5,
    logging_first_step=True,
    disable_tqdm=True,
    report_to="trackio",
    run_name="gemma4-mathvista-sft-lora",

    # Saving
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,

    # Misc
    seed=42,
    dataloader_num_workers=4,
    remove_unused_columns=False,

    # Model init kwargs
    model_init_kwargs={
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",
    },
)

# ──────────────────────────────────────────────
# Create trainer and train
# ──────────────────────────────────────────────
print("\n=== Creating SFT Trainer ===")
print(f"Model: {MODEL_NAME}")
print(f"Dataset: {DATASET_NAME} testmini ({len(dataset)} samples)")
print(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"Epochs: {training_args.num_train_epochs}")
print(f"LoRA rank: {peft_config.r}")
print(f"Push to hub: {training_args.push_to_hub} -> {HUB_MODEL_ID}")

trainer = SFTTrainer(
    model=MODEL_NAME,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
)

print("\n=== Starting SFT Training ===")
trainer.train()

# Save and push
trainer.save_model()
trainer.push_to_hub()

print(f"\n✅ Training complete! Model pushed to: https://huggingface.co/{HUB_MODEL_ID}")
