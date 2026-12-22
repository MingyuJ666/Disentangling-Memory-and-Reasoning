# Qwen2.5 soft prompts

If Thai fragments or `�` appear where you expect `<memory_0>` or `<reason_0>`, check the token IDs before retraining. See [the reported example](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/issues/1).

[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) has 151,665 tokenizer IDs and 152,064 rows in each embedding matrix. [The loader](../../model/load_model.py) appends trainable rows at 152064, but the tokenizer starts assigning prompt IDs at 151665. Those IDs bypass the trainable rows. Changing precision leaves the 399-row gap in place.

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

## Apply the workaround on a fresh run

The snippets below are manual changes for the **unquantized, non-sparse** `lora+prompt-tuning` path with `--add_soft_prompts True` and `--extract_step_type_tokens memory`. Use the same base model for training and evaluation. The repository scripts do not apply these steps automatically.

### 1. Pass the actual IDs during training

In [train.py](../../train.py), just after `tokenizer.add_tokens(special_tokens_list)`, replace the assignment to `prompt_tokens` for this run.

```python
from docs.qwen.check_alignment import check_ids

prompt_tokens = check_ids(tokenizer, special_tokens_list)
```

Pass `prompt_tokens=prompt_tokens` to `MyAutoModelForCausalLM.from_pretrained` alongside `n_tokens=num_new_tokens`. Keep the existing `initialize_tokens` argument.

### 2. Align both matrices before the loader appends or restores rows

In [model/load_model.py](../../model/load_model.py), inside `if n_tokens > 0:`, insert this immediately **before** the line that computes `orig_vocab_size`.

```python
from docs.qwen.check_alignment import MODEL, align_base

if kwargs["pretrained_model_name_or_path"] == MODEL:
    align_base(model, prompt_tokens, n_tokens)
```

The guard uses the exact Hub ID. If loading from disk, compare against your verified local snapshot path instead. The helper trims the unused tail to **151665**. Leave the existing code that adds the prompt rows and updates `model.config.vocab_size` in place. Resizing directly to 151684 would keep the original rows at the prompt IDs.

### 3. Restore the same mapping at evaluation

In [eval.py](../../eval.py), load the tokenizer from the checkpoint and the base weights from the original model. Skip `tokenizer.pad_token_id = 0` to keep the tokenizer's saved padding ID. After reading the run's `prompt_text.json`, replace the loop that splits on `>` with the following.

```python
special_tokens_list = [name for text in prompt_text.values() for name in text.split()]
```

Keep the saved `reason` and `memory` strings intact by removing the loop that sets them to `''`. Use the same `check_ids` assignment from step 1. The evaluation loader already passes `prompt_tokens`. Apply step 2 before restoring `input_embeddings.pt`, `output_embeddings.pt` and the LoRA adapter from the same run.

The repository saves the two prompt layers as PyTorch modules. For a trusted checkpoint you created yourself, PyTorch 2.6 may need the following context around the existing `load_embeddings` call in `model/load_model.py`.

```python
with torch.serialization.safe_globals([torch.nn.Embedding, torch.nn.Linear]):
    load_embeddings(model, input_embedding_file, output_embedding_file, n_tokens, orig_vocab_size)
```

## Verify before scaling up

On a batch containing both marker types, check that their new input rows receive gradients and that the logits width equals `len(tokenizer)`. Save and reload, then compare logits in evaluation mode. Retrain from the base model if the original run used the mismatched mapping. Changing the loader at evaluation cannot recover missed updates.

A small two-layer Qwen model with the full tokenizer passed the gradient, marker-generation and reload checks. We have not repeated full 7B training or measured a change in benchmark accuracy.
