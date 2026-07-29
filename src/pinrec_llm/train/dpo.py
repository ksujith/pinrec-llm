"""Direct Preference Optimization on ranking preference pairs via TRL.

Starts from the SFT adapter (recommended) or the base model, and optimizes
the DPO objective on (chosen, rejected) ranking completions.
"""

from __future__ import annotations

from pathlib import Path


def train_dpo(config: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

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
    if config.get("sft_adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config["sft_adapter"])
        model = model.merge_and_unload()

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

    dpo_config = DPOConfig(
        output_dir=str(output_dir),
        beta=config.get("beta", 0.1),
        num_train_epochs=config.get("epochs", 1),
        per_device_train_batch_size=config.get("batch_size", 1),
        gradient_accumulation_steps=config.get("grad_accum", 16),
        learning_rate=config.get("learning_rate", 5e-6),
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_length=config.get("max_seq_length", 2048),
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        report_to=config.get("report_to", "none"),
        seed=config.get("seed", 42),
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    print(f"DPO adapter saved to {output_dir / 'final'}")
