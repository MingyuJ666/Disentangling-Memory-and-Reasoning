# Qwen2.5 soft prompts

**Resolved in [`b471775`](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/commit/b471775).** The training and evaluation scripts now align soft prompt IDs automatically for unquantized Qwen2.5-7B-Instruct with non-sparse attention. This fixes the Thai fragments and `�` characters that appeared in place of `<memory_0>` or `<reason_0>` in [issue #1](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/issues/1).

[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) has 151,665 tokenizer IDs and 152,064 rows in each embedding matrix. The original loader appended trainable rows at ID 152064, while the tokenizer assigned prompt IDs starting at 151665. The [updated loader](../../model/load_model.py) trims the 399 unused rows before creating or restoring the prompt layers.

We trained for 96 steps on StrategyQA and reloaded the checkpoint. All three test examples generated complete `memory`, `reason` and `answer` marker groups without garbled characters.

**Older checkpoints** trained with misaligned IDs need retraining from the base model. Updating the evaluation code alone cannot recover missed training updates.

## Check the mapping without downloading weights

Run [check_alignment.py](check_alignment.py) from the repository root. It reads the config and tokenizer only. We tested the example with PyTorch 2.6.0, Transformers 4.45.2, Tokenizers 0.20.3 and PEFT 0.12.0. The older versions in the root requirements file predate Qwen2.5 support.

```bash
python docs/qwen/check_alignment.py --general 3 --special 4
```

For a local snapshot, add `--base /path/to/Qwen2.5-7B-Instruct`. To check a saved tokenizer, also pass `--checkpoint /path/to/checkpoint-N` and the counts from training.

| Check | Expected for this example |
| --- | --- |
| First new ID | 151665 |
| Prompt IDs in `memory` mode | 151665–151683 (19 markers) |
| `<reason_0>` / `<memory_0>` | 151676 / 151680 |
| Logits width after alignment | 151684 |

A tokenizer check alone cannot tell you which weights a checkpoint trained.

## Train and evaluate

Use a separate environment with a CUDA-compatible PyTorch installation. The root requirements pin Transformers 4.31.0, which predates Qwen2.5. The Qwen dependency file uses Transformers 4.45.2 and Accelerate 0.34.2. Accelerate 0.33.0 calls a missing `AdamW.train()` method in this combination.

Run these commands from the repository root with the included StrategyQA files. Choose a fresh output directory for each run.

```bash
python -m pip install -r requirements-qwen.txt
export CUDA_VISIBLE_DEVICES=0
export OUTPUT_DIR="checkpoints/qwen-strategyqa-$(date +%Y%m%d-%H%M%S)"
bash train.sh
CHECKPOINT="$OUTPUT_DIR" bash eval.sh
```

The scripts default to Qwen2.5-7B-Instruct with BF16, MLP LoRA, and 19 soft prompts. Set `DATASET` and `MODEL` consistently for both scripts. The Qwen alignment path requires an unquantized, non-sparse model. The scripts forward extra command-line arguments to the Python entry points.

Both entry points check the tokenizer IDs and marker order. Evaluation uses the saved tokenizer, prompt definitions, adapter and prompt layers. It accepts either the final output directory or a checkpoint-N subdirectory with prompt_text.json in its parent.
