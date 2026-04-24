import os
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig

# Trackio monitoring
os.environ["TRACKIO_SPACE_ID"] = "szaher/gemma4-sft-trackio"
os.environ["TRACKIO_PROJECT"] = "gemma4-sft"

# Model and dataset
MODEL_ID = "google/gemma-4-E4B-it"
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
OUTPUT_MODEL_ID = "szaher/gemma-4-E4B-it-ultrachat-sft"

# Load dataset - use train_sft split which has 'messages' column
dataset = load_dataset(DATASET_ID, split="train_sft")

# Use a subset for practical training time (50k examples)
dataset = dataset.shuffle(seed=42).select(range(min(50000, len(dataset))))

# LoRA config for memory-efficient fine-tuning
# Target the attention layers of the text model
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

# Training config
training_args = SFTConfig(
    output_dir="./gemma4-sft-output",
    # Hub
    push_to_hub=True,
    hub_model_id=OUTPUT_MODEL_ID,
    # Training
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    max_length=2048,
    # bf16
    bf16=True,
    # Logging
    logging_strategy="steps",
    logging_steps=10,
    logging_first_step=True,
    disable_tqdm=True,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,
    # Trackio
    report_to="trackio",
    run_name="gemma4-e4b-sft-ultrachat-lora",
    # Misc
    seed=42,
    dataloader_num_workers=4,
    # Model init kwargs
    model_init_kwargs={
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    },
)

# Create trainer
trainer = SFTTrainer(
    model=MODEL_ID,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
)

# Train
trainer.train()

# Save and push to hub
trainer.save_model()
trainer.push_to_hub()

print(f"\n✅ Training complete! Model pushed to: https://huggingface.co/{OUTPUT_MODEL_ID}")
