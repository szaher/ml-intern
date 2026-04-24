"""
Fine-tune Gemma 4 E4B-it on AI4Math/MathVista testmini split using GRPO with vLLM (Ray-backed).

Reference implementation: trl/examples/scripts/grpo_vlm.py
Model: google/gemma-4-E4B-it (~8B params, VLM)
Dataset: AI4Math/MathVista testmini split
Method: GRPO with vLLM colocate mode (uses Ray internally for distributed inference)
"""

import re
import torch
import trackio
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from trl.rewards import accuracy_reward, think_format_reward


# ──────────────────────────────────────────────
# Trackio monitoring
# ──────────────────────────────────────────────
trackio.init(project="gemma4-mathvista-grpo", name="run-1")


# ──────────────────────────────────────────────
# Dataset preparation
# ──────────────────────────────────────────────
dataset = load_dataset("AI4Math/MathVista", split="testmini")

print(f"Dataset size: {len(dataset)}")
print(f"Columns: {dataset.column_names}")
print(f"Sample answer: {dataset[0]['answer']}")
print(f"Sample query: {dataset[0]['query'][:200]}")

SYSTEM_PROMPT = (
    "A conversation between user and assistant. The user asks a math question with an image, "
    "and the assistant solves it. The assistant first thinks about the reasoning process in the mind "
    "and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think></think> tags, i.e., "
    "<think>\nThis is my reasoning.\n</think>\nThe answer is \\boxed{answer}."
)


def make_conversation(example):
    """Convert MathVista format to conversational format for GRPO VLM training."""
    # Use the query field which includes hints about expected answer format
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": example["query"],
        },
    ]
    return {
        "prompt": prompt,
        "solution": str(example["answer"]),  # accuracy_reward expects 'solution' column
    }


dataset = dataset.map(make_conversation)

# Rename decoded_image to image (what TRL expects for VLM training)
dataset = dataset.rename_column("decoded_image", "image")

# Convert images to RGB (some might be RGBA/grayscale)
def convert_to_rgb(example):
    img = example["image"]
    if img is not None and img.mode != "RGB":
        img = img.convert("RGB")
    example["image"] = img
    return example

dataset = dataset.map(convert_to_rgb)

# Filter out samples with very large images to avoid OOM
def filter_big_images(example):
    img = example["image"]
    if img is None:
        return False
    w, h = img.size
    return w <= 1024 and h <= 1024

original_len = len(dataset)
dataset = dataset.filter(filter_big_images)
print(f"Filtered dataset: {len(dataset)} (from {original_len})")

# Print a sample to verify format
print(f"\nSample prompt: {dataset[0]['prompt']}")
print(f"Sample solution: {dataset[0]['solution']}")
print(f"Sample image size: {dataset[0]['image'].size}")


# ──────────────────────────────────────────────
# Custom reward function for MathVista
# ──────────────────────────────────────────────
def mathvista_format_reward(completions, **kwargs):
    """
    Reward for proper format: should have <think>...</think> and then an answer.
    More lenient than think_format_reward since MathVista has diverse answer types.
    """
    pattern = r"<think>.*?</think>"
    rewards = []
    for completion in completions:
        content = completion[0]["content"] if isinstance(completion, list) else completion
        if re.search(pattern, content, re.DOTALL):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


# ──────────────────────────────────────────────
# Training config
# ──────────────────────────────────────────────
MODEL_NAME = "google/gemma-4-E4B-it"
OUTPUT_DIR = "gemma4-mathvista-grpo"
HUB_MODEL_ID = "szaher/gemma4-mathvista-grpo"

training_args = GRPOConfig(
    output_dir=OUTPUT_DIR,
    hub_model_id=HUB_MODEL_ID,
    push_to_hub=True,

    # Training hyperparameters
    learning_rate=1e-6,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    bf16=True,

    # GRPO specific
    num_generations=4,
    max_completion_length=1024,
    temperature=0.9,
    loss_type="dapo",
    scale_rewards="group",
    beta=0.0,  # No KL penalty

    # vLLM for fast generation (uses Ray internally)
    use_vllm=True,
    vllm_mode="colocate",
    vllm_model_impl="transformers",  # Required for VLM models like Gemma 4
    vllm_gpu_memory_utilization=0.4,

    # Logging
    logging_steps=1,
    logging_strategy="steps",
    logging_first_step=True,
    disable_tqdm=True,
    log_completions=True,
    report_to=["trackio"],
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,

    # Remove unused columns must be False for VLM (need image column)
    remove_unused_columns=False,
)

# Model init kwargs
training_args.model_init_kwargs = {
    "attn_implementation": "eager",
    "dtype": torch.bfloat16,
}


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────
trainer = GRPOTrainer(
    model=MODEL_NAME,
    args=training_args,
    reward_funcs=[mathvista_format_reward, accuracy_reward],
    reward_weights=[0.3, 1.0],  # Accuracy matters more than format
    train_dataset=dataset,
)

print("\n=== Starting GRPO Training ===")
print(f"Model: {MODEL_NAME}")
print(f"Dataset: AI4Math/MathVista testmini ({len(dataset)} samples)")
print(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"Num generations per prompt: {training_args.num_generations}")
print(f"Max completion length: {training_args.max_completion_length}")
print(f"Using vLLM: {training_args.use_vllm} (mode: {training_args.vllm_mode})")
print(f"Push to hub: {training_args.push_to_hub} -> {HUB_MODEL_ID}")

trainer.train()

# Save and push
trainer.save_model(OUTPUT_DIR)
trainer.push_to_hub()

print(f"\n=== Training Complete ===")
print(f"Model saved to: https://huggingface.co/{HUB_MODEL_ID}")
