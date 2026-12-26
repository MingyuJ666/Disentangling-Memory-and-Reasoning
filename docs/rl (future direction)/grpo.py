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

from process_reward import features, process_score
from load_data.preprocess import MemoryStepType, StrategyQAData_Ours
from model.load_model import MyAutoModelForCausalLM
from model.qwen_alignment import MODEL, check_ids

HERE = Path(__file__).resolve().parent


def run(groups, evaluate, max_length, sft, int8, new_tokens=256, process_weight=0., output=None, batch_size=32):
    set_seed(42)
    split = "test" if evaluate else "train"
    tokenizer = AutoTokenizer.from_pretrained(sft, padding_side="left")
    prompt_file = sft / "prompt_text.json"
    if not prompt_file.exists():
        prompt_file = sft.parent / "prompt_text.json"
    prompts = json.loads(prompt_file.read_text())
    predictor = MemoryStepType()
    dataset = StrategyQAData_Ours(split, prompts, add_soft_prompts=True,
                                  tokenizer=tokenizer, step_type_predictor=predictor)
    rows = [row for row in dataset.data if row["cot_steps"]]
    assert len(rows) == len(dataset)
    if not evaluate:
        random.shuffle(rows)
    rows = rows[:groups]
    print(f"{type(dataset).__name__} {split} rows={len(rows)} sft={sft} "
          f"process_weight={process_weight} new_tokens={new_tokens}", flush=True)
    ids = check_ids(tokenizer, " ".join(prompts.values()).split())
    if int8:
        from model import load_model
        from paper_sft import align_int8
        load_model.align_base = align_int8
    base = MyAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=MODEL, device_map="cuda", load_in_8bit=int8,
        torch_dtype=torch.float32 if int8 else torch.bfloat16,
        parameter_efficient_mode="lora+prompt-tuning", prompt_tokens=ids, n_tokens=len(ids),
        input_embedding_file=sft / "input_embeddings.pt",
        output_embedding_file=sft / "output_embeddings.pt",
    )
    model = PeftModel.from_pretrained(base, evaluate or sft, is_trainable=not evaluate)
    model.eval()  # Disable dropout for both sampling and scoring.
    if evaluate:
        predictions = []
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
        updates = 0

    limit = {"max_length": max_length} if max_length else {"max_new_tokens": new_tokens}
    size = 128 if evaluate else batch_size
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
        process_values = []
        active = 0
        finished = sum(bool(re.search(r"The answer is: (true|false)\s*\Z", t, re.I)) for t in texts)
        for j, row in enumerate(batch):
            target = "The answer is: " + row["answer"]
            samples = texts[4*j:4*j+4]
            correct = [t.strip().endswith(target) for t in samples]
            scores.append(sum(correct))
            partial = [0.] * 4
            if process_weight:
                steps = row["cot_steps"]
                labels = predictor.predict("\n".join(steps))
                assert len(labels) == len(steps)
                refs = [(k, features(step.split(":", 1)[1])) for k, step in zip(labels, steps)]
                refs = [(kind, words) for kind, words in refs if words]
                partial = [process_score(t, refs, prompts) for t in samples]
            process_values.extend(partial)
            reward = torch.tensor([float(c) + process_weight*p for c, p in zip(correct, partial)],
                                  dtype=torch.float32, device=model.device)
            if reward.max() == reward.min():
                continue
            active += 1
            # Bound the influence of tiny lexical differences in answer ties.
            advantage = (reward - reward.mean()) / reward.std().clamp_min(0.25)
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

        if active:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        print(f"active={active}/{len(batch)} finished={finished}/{len(texts)} "
              f"mean_process={sum(process_values)/len(texts):.4f}")
        print(f"train {i+len(batch)} updates={updates} scores={scores}")

    if evaluate:
        correct = sum(p == r["answer"] for p, r in zip(predictions, rows))
        print(f"invalid={predictions.count(None)}")
        print(f"predictions={json.dumps(predictions)}")
        print(f"accuracy={correct}/{len(rows)} ({correct/len(rows):.2%})")
        return
    if updates:
        out = output or HERE / datetime.now().strftime("run-%Y%m%d-%H%M%S")
        model.save_pretrained(out, save_embedding_layers=False)
        tokenizer.save_pretrained(out)
        for name in ("prompt_text.json", "input_embeddings.pt", "output_embeddings.pt"):
            shutil.copy(prompt_file if name == "prompt_text.json" else sft / name, out)
        print(out)
    else:
        raise RuntimeError("No reward variation. Try more groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--sft", type=Path, default=HERE / "run-strategyqa/sft/checkpoint-100", help="SFT checkpoint with soft prompts")
    parser.add_argument("--groups", type=int, help="Number of questions (default: one epoch)")
    parser.add_argument("--evaluate", type=Path, help="Adapter directory for greedy testing")
    parser.add_argument("--max-length", type=int, help="Total token budget including padded input")
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--process-weight", type=float, default=0.)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not 0 <= args.process_weight < 1 or min(args.batch_size, args.new_tokens) < 1:
        parser.error("Check reward weight and batch/token limits")
    run(args.groups, args.evaluate, args.max_length, args.sft, args.int8, args.new_tokens, args.process_weight, args.output, args.batch_size)
