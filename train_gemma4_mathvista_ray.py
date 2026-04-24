"""
Fine-tune Gemma 4 E4B-it on AI4Math/MathVista testmini split using SFT + QLoRA.

Reference implementation: TRL SFT docs (VLM section) + trl-lib/llava-instruct-mix format
Model: google/gemma-4-E4B-it (~8B params, VLM with vision encoder)
Dataset: AI4Math/MathVista testmini split (1000 samples)
Method: SFT with QLoRA (4-bit quantization + LoRA) for T4 GPU (16GB VRAM)
Hardware: 1x NVIDIA T4 (16GB) via Ray cluster on OpenShift AI
"""

import os

# Fix cache directories for container environments with restricted permissions
os.environ["HF_HOME"] = "/tmp/hf_home"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_home/transformers"
os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_home/datasets"
os.makedirs("/tmp/hf_home", exist_ok=True)
os.makedirs("/tmp/hf_home/transformers", exist_ok=True)
os.makedirs("/tmp/hf_home/datasets", exist_ok=True)

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
MODEL_NAME = "google/gemma-4-E4B-it"
DATASET_NAME = "AI4Math/MathVista"
OUTPUT_DIR = "/tmp/gemma4-mathvista-sft-output"
HUB_MODEL_ID = "szaher/gemma4-mathvista-sft"

# Login to HF
hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    from huggingface_hub import login
    login(token=hf_token)
    print("Logged in to Hugging Face Hub")
else:
    print("WARNING: HF_TOKEN not set. Push to hub will fail.")

# ──────────────────────────────────────────────
# Load and prepare dataset
# ──────────────────────────────────────────────
print("Loading dataset...")
dataset = load_dataset(DATASET_NAME, split="testmini")
print(f"Dataset size: {len(dataset)}")
print(f"Columns: {dataset.column_names}")
print(f"Sample question: {dataset[0]['question'][:100]}...")
print(f"Sample answer: {dataset[0]['answer']}")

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
    - image: single PIL image (TRL expects 'image' or 'images' column)
    """
    # Build the user message content with image + text
    user_content = [
        {"type": "image"},
        {"type": "text", "text": example["query"]},
    ]

    # Build the answer
    answer = str(example["answer"])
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

# Remove the string 'image' column (file path) and rename 'decoded_image' (PIL) -> 'image'
# TRL expects 'image' or 'images' column with PIL Image objects
dataset = dataset.remove_columns(["image"])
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
# Load model with 4-bit quantization manually
# This gives us full control over device_map
# ──────────────────────────────────────────────
print("\n=== Loading model with 4-bit quantization ===")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Load the model with device_map targeting only GPU 0
# Force everything onto GPU - 8B params at 4-bit is ~5GB, T4 has 15GB
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map={"": 0},  # Force all layers to GPU 0
    attn_implementation="eager",
    torch_dtype=torch.float16,
)

# Load processor
processor = AutoProcessor.from_pretrained(MODEL_NAME)

print(f"Model loaded successfully on device: {model.device}")
print(f"Model dtype: {model.dtype}")

# Debug: print all module names that contain 'proj' to find correct LoRA targets
print("\n=== Module names containing 'proj' (first 20) ===")
proj_modules = [(name, type(module).__name__) for name, module in model.named_modules() if 'proj' in name and not '.' in name.split('.')[-1]]
# Get unique paths patterns
import re
patterns = set()
for name, mtype in proj_modules:
    # Replace layer numbers with 'N'
    pattern = re.sub(r'\.\d+\.', '.N.', name)
    patterns.add(f"{pattern} ({mtype})")
for p in sorted(patterns):
    print(f"  {p}")
print(f"Total proj modules: {len(proj_modules)}")

# Also print first few specific module names
for name, mtype in proj_modules[:10]:
    print(f"  Full: {name} -> {mtype}")

# ──────────────────────────────────────────────
# LoRA config
# ──────────────────────────────────────────────
# Only target the text/language model's linear layers, NOT vision/audio encoder's Gemma4ClippableLinear
# The language model layers are: model.language_model.layers.N.self_attn.{q,k,v,o}_proj (Linear4bit)
# Build list of target modules manually from model
lora_target_modules = []
for name, module in model.named_modules():
    if "language_model" in name and any(
        name.endswith(suffix)
        for suffix in ["q_proj", "k_proj", "v_proj", "o_proj"]
    ):
        lora_target_modules.append(name)

print(f"\nLoRA target modules count: {len(lora_target_modules)}")
print(f"Sample targets: {lora_target_modules[:3]}")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=lora_target_modules,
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
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=37,  # ~10% of 375 steps (1000 samples / 8 eff batch * 3 epochs)
    weight_decay=0.01,

    # VLM: don't truncate (could remove image tokens)
    max_length=None,

    # Disable mixed precision - the model is already quantized (4-bit with float16 compute)
    # Using fp16 GradScaler causes dtype mismatch with bf16 LoRA adapters
    fp16=False,
    bf16=False,

    # Logging
    logging_strategy="steps",
    logging_steps=5,
    logging_first_step=True,
    disable_tqdm=True,

    # Saving
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,

    # Misc
    seed=42,
    dataloader_num_workers=2,
    remove_unused_columns=False,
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
print(f"Quantization: 4-bit NF4 (QLoRA)")
print(f"Push to hub: {training_args.push_to_hub} -> {HUB_MODEL_ID}")

trainer = SFTTrainer(
    model=model,
    processing_class=processor,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
)

# Print model info
trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
all_params = sum(p.numel() for p in trainer.model.parameters())
print(f"\nTrainable params: {trainable_params:,} ({100 * trainable_params / all_params:.2f}%)")
print(f"Total params: {all_params:,}")

print("\n=== Starting SFT Training ===")
trainer.train()

# Save and push
print("\n=== Saving model ===")
trainer.save_model()
trainer.push_to_hub()

print(f"\n✅ Training complete! Model pushed to: https://huggingface.co/{HUB_MODEL_ID}")
