# Qwen2.5 soft prompts

If Thai fragments or `�` appear where you expect `<memory_0>` or `<reason_0>`, check the token IDs before retraining. See [the reported example](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/issues/1).

[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) has 151,665 tokenizer IDs and 152,064 rows in each embedding matrix. [The original loader](../../model/load_model.py) appended trainable rows at 152064, but the tokenizer starts assigning prompt IDs at 151665. Those IDs bypass the trainable rows. Changing precision leaves the 399-row gap in place.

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

The [main loader](../../model/load_model.py) trims the unused rows before adding the trainable input and output layers. Both entry points check the tokenizer IDs and marker order. Evaluation uses the saved tokenizer, prompt definitions, adapter and prompt layers. It accepts either the final output directory or a checkpoint-N subdirectory with prompt_text.json in its parent.

Retrain from the base model if the old loader trained the wrong rows. Correcting the mapping during evaluation cannot recover missed updates.
