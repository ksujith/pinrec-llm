"""Instruction tuning (SFT) with LoRA via TRL's SFTTrainer.

Heavy dependencies (torch/transformers/peft/trl) are imported lazily so the
rest of the package works without the `train` extra installed.
"""

from __future__ import annotations

from pathlib import Path


def train_sft(config: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    model_name = config["model_name"]
    output_dir = Path(config["output_dir"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    dataset = load_dataset("json", data_files=config["train_file"], split="train")
    if config.get("max_examples"):
        dataset = dataset.select(range(min(config["max_examples"], len(dataset))))

    peft_config = LoraConfig(
        r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.05),
        target_modules=config.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        task_type="CAUSAL_LM",
    )

    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=config.get("epochs", 2),
        per_device_train_batch_size=config.get("batch_size", 2),
        gradient_accumulation_steps=config.get("grad_accum", 8),
        learning_rate=config.get("learning_rate", 2e-4),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_length=config.get("max_seq_length", 2048),
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        report_to=config.get("report_to", "none"),
        seed=config.get("seed", 42),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    print(f"SFT adapter saved to {output_dir / 'final'}")
