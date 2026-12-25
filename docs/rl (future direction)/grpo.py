"""Single-update GRPO on StrategyQA, starting from the Qwen SFT adapter."""
import argparse
import json
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, set_seed

from model.load_model import MyAutoModelForCausalLM
from model.qwen_alignment import MODEL, check_ids

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SFT = ROOT / "qwen-runs/main"
DATA = ROOT / "load_data/dataset_folder"


def run(groups, evaluate, max_length):
    set_seed(42)
    split = "test" if evaluate else "train"
    rows = json.loads((DATA / f"StrategyQA_{split}_clean.json").read_text())
    rows = [r for r in rows if r["split"] == split]
    if not evaluate:
        random.shuffle(rows)
    rows = rows[:groups]
    tokenizer = AutoTokenizer.from_pretrained(SFT, padding_side="left")
    prompts = json.loads((SFT / "prompt_text.json").read_text())
    ids = check_ids(tokenizer, " ".join(prompts.values()).split())
    base = MyAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=MODEL, torch_dtype=torch.bfloat16, device_map="cuda",
        parameter_efficient_mode="lora+prompt-tuning", prompt_tokens=ids, n_tokens=len(ids),
        input_embedding_file=SFT / "input_embeddings.pt",
        output_embedding_file=SFT / "output_embeddings.pt",
    )
    model = PeftModel.from_pretrained(base, evaluate or SFT, is_trainable=not evaluate)
    model.eval()  # Disable dropout for both sampling and scoring.
    if evaluate:
        predictions = []
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
        updates = 0

    limit = {"max_length": max_length} if max_length else {"max_new_tokens": 256}
    size = 128 if evaluate else 32
    for i in range(0, len(rows), size):
        batch = rows[i:i+size]
        questions = [f"Question: {r['question']}\n " + prompts["prefix"] for r in batch]
        inputs = tokenizer(questions, padding=True, return_tensors="pt").to(model.device)
        start = inputs.input_ids.size(1)
        seq = model.generate(
            **inputs, do_sample=not evaluate, num_return_sequences=1 if evaluate else 4,
            **limit, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        )
        texts = tokenizer.batch_decode(seq[:, start:], skip_special_tokens=True)
        if evaluate:
            for text in texts:
                match = re.search(r"The answer is: (true|false)\b", text, re.I)
                predictions.append(match[1].title() if match else None)
            print(f"test {len(predictions)}")
            continue

        # Score each group separately to bound memory. Update once per batch.
        scores = []
        for j, row in enumerate(batch):
            target = "The answer is: " + row["answer"]
            rewards = [t.strip().endswith(target) for t in texts[4*j:4*j+4]]
            scores.append(sum(rewards))
            if scores[-1] in (0, 4):
                continue
            reward = torch.tensor(rewards, dtype=torch.float32, device=model.device)
            advantage = (reward - reward.mean()) / reward.std()
            tokens = seq[4*j:4*j+4, start:]
            stop = (tokens == tokenizer.eos_token_id) | (tokens == tokenizer.pad_token_id)
            mask = stop.cumsum(1) - stop.long() == 0
            # Strip left padding so positions match generation.
            prompt = inputs.input_ids[j][inputs.attention_mask[j].bool()].expand(4, -1)
            ids = torch.cat((prompt, tokens), dim=1)
            logits = model(ids, use_cache=False).logits[:, prompt.size(1)-1:-1]
            logp = logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
            # Single on-policy step, clipping inactive at ratio 1, KL beta=0.
            ratio = (logp - logp.detach()).exp()
            loss = -(((ratio * mask).sum(1) / mask.sum(1)) * advantage).mean()
            (loss / len(batch)).backward()
            del logits, logp, ratio, loss

        if any(0 < n < 4 for n in scores):
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        print(f"train {i+len(batch)} updates={updates} scores={scores}")

    if evaluate:
        correct = sum(p == r["answer"] for p, r in zip(predictions, rows))
        print(f"invalid={predictions.count(None)}")
        print(f"predictions={json.dumps(predictions)}")
        print(f"accuracy={correct}/{len(rows)} ({correct/len(rows):.2%})")
        return
    if updates:
        out = HERE / datetime.now().strftime("run-%Y%m%d-%H%M%S")
        model.save_pretrained(out, save_embedding_layers=False)
        tokenizer.save_pretrained(out)
        for name in ("prompt_text.json", "input_embeddings.pt", "output_embeddings.pt"):
            shutil.copy(SFT / name, out)
        print(out)
    else:
        print("No reward variation. Try more groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, help="Number of questions (default: one epoch)")
    parser.add_argument("--evaluate", type=Path, help="Adapter directory for greedy testing")
    parser.add_argument("--max-length", type=int, help="Total token budget including padded input")
    args = parser.parse_args()
    run(args.groups, args.evaluate, args.max_length)
