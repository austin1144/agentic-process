"""Fine-tune a small open model with LoRA on ~5K examples (Q20).

Run on a GPU box (Azure ML compute: Standard_NC24ads_A100_v4, or a single 24 GB card with QLoRA):
    pip install "transformers>=4.45" "peft>=0.13" "trl>=0.11" datasets accelerate bitsandbytes
    python -m lab.finetune.lora_train --data data/train.jsonl --base Qwen/Qwen2.5-1.5B-Instruct

Data format (JSONL), one example per line, chat format:
    {"messages": [{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}

Judgment calls to explain in an interview:
- 5K examples is enough to teach FORMAT, STYLE, or a narrow TASK (classification, extraction,
  tone), not new KNOWLEDGE. For knowledge, use RAG (Q19).
- Hold out 10% for eval, plus a task-specific eval set that you also run on the base model:
  if fine-tuned doesn't beat "base + good prompt + few-shot", don't ship it.
- LoRA rank r=8..32, alpha = 2r, dropout 0.05, target all linear projections. Higher r =
  more capacity and more overfit risk on 5K.
- LR ~1e-4..2e-4 for LoRA (10x full-FT), 2-3 epochs, cosine schedule, warmup 3%.
  Watch eval loss: it rising while train loss falls = overfitting, stop earlier.
- Train only on assistant tokens (loss masking), otherwise the model learns to predict prompts.
- QLoRA (4-bit base) fits 7B on one 24 GB GPU; small quality cost.
- Catastrophic forgetting: check a few general prompts before/after.
- Ship: merge adapter for simple serving, or keep adapters separate and hot-swap (vLLM multi-LoRA).
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="out/lora")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--qlora", action="store_true")
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    ds = load_dataset("json", data_files=a.data)["train"].train_test_split(test_size=0.1, seed=42)
    tok = AutoTokenizer.from_pretrained(a.base)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if a.qlora else None
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, quantization_config=quant, device_map="auto")

    lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        per_device_train_batch_size=8, gradient_accumulation_steps=2, bf16=True, logging_steps=20,
        eval_strategy="steps", eval_steps=100, save_steps=100, load_best_model_at_end=True,
        assistant_only_loss=True,  # loss only on assistant tokens
        report_to="none",  # or "azure_ml" / "mlflow" on Azure ML
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["test"],
                         peft_config=lora, processing_class=tok)
    trainer.train()
    trainer.save_model(a.out)
    print("saved adapter to", a.out, "| eval:", trainer.evaluate())


if __name__ == "__main__":
    main()
