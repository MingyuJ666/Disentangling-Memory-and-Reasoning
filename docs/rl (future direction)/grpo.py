"""Train StrategyQA GRPO from a Qwen SFT adapter. Use eval.sh for scoring."""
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
from model.load_model import MyAutoModelForCausalLM, save_pretrained as save_prompt_layers
from model.qwen_alignment import MODEL, check_ids

HERE = Path(__file__).resolve().parent


def enable_step_embeddings(model, tokenizer, prompts):
    """Update only memory/reason rows. AdamW uses zero weight decay."""
    inputs = model.get_input_embeddings()
    outputs = model.get_output_embeddings().new_linear
    names = [name for kind in ("memory", "reason") for name in prompts[kind].split()]
    rows = [i - inputs.num_original_tokens for i in tokenizer.convert_tokens_to_ids(names)]
    weights = (inputs.new_embedding.weight, outputs.weight)
    n = inputs.new_embedding.num_embeddings
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= n:
        raise ValueError("Invalid memory/reason prompt IDs")
    outputs.bias.requires_grad_(False)
    for weight in weights:
        if weight.shape[0] != n:
            raise ValueError("Inconsistent prompt table sizes")
        frozen = torch.ones(n, dtype=torch.bool, device=weight.device)
        frozen[rows] = False
        weight.requires_grad_(True)
        weight.register_hook(lambda grad, mask=frozen: grad.masked_fill(mask[:, None], 0))
    print(f"Trainable input/output prompt rows: {rows}")


def epoch_batches(rows, batch_size, num_epochs):
    # The first shuffle happens before selecting the optional subset.
    for epoch in range(1, num_epochs + 1):
        if epoch > 1:
            random.shuffle(rows)
        for start in range(0, len(rows), batch_size):
            yield epoch, start, rows[start:start + batch_size]


def run(groups, max_length, sft, int8, new_tokens=256, process_weight=0., output=None, batch_size=32,
        train_step_embeddings=False, num_epochs=1):
    if num_epochs < 1:
        raise ValueError("num_epochs must be positive")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(sft, padding_side="left")
    prompt_file = sft / "prompt_text.json"
    if not prompt_file.exists():
        prompt_file = sft.parent / "prompt_text.json"
    prompts = json.loads(prompt_file.read_text())
    predictor = MemoryStepType()
    dataset = StrategyQAData_Ours("train", prompts, add_soft_prompts=True,
                                  tokenizer=tokenizer, step_type_predictor=predictor)
    rows = [row for row in dataset.data if row["cot_steps"]]
    assert len(rows) == len(dataset)
    random.shuffle(rows)
    rows = rows[:groups]
    print(f"{type(dataset).__name__} train rows={len(rows)} sft={sft} "
          f"process_weight={process_weight} new_tokens={new_tokens}", flush=True)
    ids = check_ids(tokenizer, " ".join(prompts.values()).split())
    base = MyAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=MODEL, device_map="cuda", load_in_8bit=int8,
        torch_dtype=torch.float32 if int8 else torch.bfloat16,
        parameter_efficient_mode="lora+prompt-tuning", prompt_tokens=ids, n_tokens=len(ids),
        input_embedding_file=sft / "input_embeddings.pt",
        output_embedding_file=sft / "output_embeddings.pt",
    )
    model = PeftModel.from_pretrained(base, sft, is_trainable=True)
    model.eval()  # Disable dropout for both sampling and scoring.
    if train_step_embeddings:
        enable_step_embeddings(model, tokenizer, prompts)
    else:
        model.get_input_embeddings().new_embedding.requires_grad_(False)
        model.get_output_embeddings().new_linear.requires_grad_(False)
        print("Frozen step embeddings")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
    updates = 0

    limit = {"max_length": max_length} if max_length else {"max_new_tokens": new_tokens}
    for epoch, i, batch in epoch_batches(rows, batch_size, num_epochs):
        questions = [f"Question: {r['question']}\n " + prompts["prefix"] for r in batch]
        inputs = tokenizer(questions, padding=True, return_tensors="pt").to(model.device)
        start = inputs.input_ids.size(1)
        seq = model.generate(
            **inputs, do_sample=True, num_return_sequences=4,
            **limit, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        )
        texts = tokenizer.batch_decode(seq[:, start:], skip_special_tokens=True)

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
        print(f"epoch={epoch}/{num_epochs} train {i+len(batch)}/{len(rows)} updates={updates} scores={scores}")

    if not updates:
        raise RuntimeError("No reward variation. Try more groups.")
    out = output or HERE / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    model.save_pretrained(out, save_embedding_layers=False)
    tokenizer.save_pretrained(out)
    shutil.copy(prompt_file, out)
    if train_step_embeddings:
        save_prompt_layers(model, out)
    else:
        for name in ("input_embeddings.pt", "output_embeddings.pt"):
            shutil.copy(sft / name, out)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument("--freeze-step-embeddings", dest="train_step_embeddings", action="store_false",
                       help="Freeze memory and reason embeddings during GRPO (default)")
    steps.add_argument("--train-step-embeddings", action="store_true",
                       help="Train memory and reason input/output rows alongside LoRA")
    parser.set_defaults(train_step_embeddings=False)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--sft", type=Path, default=HERE / "run-strategyqa/sft/checkpoint-100", help="SFT checkpoint with soft prompts")
    parser.add_argument("--num-epochs", type=int, default=1, help="GRPO passes over the training set (default: 1)")
    parser.add_argument("--groups", type=int, help="Limit training to a fixed subset of questions")
    parser.add_argument("--max-length", type=int, help="Total token budget including padded input")
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--process-weight", type=float, default=0.)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.num_epochs < 1:
        parser.error("--num-epochs must be a positive integer")
    if not 0 <= args.process_weight < 1 or min(args.batch_size, args.new_tokens) < 1:
        parser.error("Check reward weight and batch/token limits")
    run(**vars(args))
