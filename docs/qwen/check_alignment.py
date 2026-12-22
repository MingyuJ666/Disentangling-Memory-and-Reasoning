"""Check Qwen2.5-7B-Instruct prompt IDs without downloading model weights."""

import argparse

from transformers import AutoConfig, AutoTokenizer


MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE_IDS = 151665
BASE_ROWS = 152064


def marker_names(general=3, special=4):
    """Follow train.py's insertion order in memory mode."""
    if general < 0 or special < 1:
        raise ValueError("Use --general >= 0 and --special >= 1.")
    groups = ("prefix", "answer", "assignment", "reason", "memory")
    return [
        f"<{group}_{i}>"
        for group in groups
        for i in range(general if group == "prefix" else special)
    ]


def check_ids(tokenizer, names):
    """Use the same check after training-time registration or checkpoint reload."""
    ids = tokenizer.convert_tokens_to_ids(names)
    end = BASE_IDS + len(names)
    if not names or len(tokenizer) != end or ids != list(range(BASE_IDS, end)):
        raise ValueError("Check the base tokenizer, marker count and insertion order.")
    for name, index in zip(names, ids):
        if tokenizer.encode(name, add_special_tokens=False) != [index]:
            raise ValueError(f"{name} does not encode as a single ID.")
    return ids


def align_base(model, prompt_ids, n_tokens):
    """Trim the unused tail of a fresh, unquantized base before wrapping it."""
    if model.config.model_type != "qwen2" or getattr(model, "is_quantized", False):
        raise ValueError("Use an unquantized Qwen2.5-7B-Instruct base.")
    if n_tokens < 1 or prompt_ids != list(range(BASE_IDS, BASE_IDS + n_tokens)):
        raise ValueError("Pass the checked prompt IDs in training order.")

    def sizes():
        return (model.get_input_embeddings().weight.shape[0],
                model.get_output_embeddings().weight.shape[0])

    if sizes() != (BASE_ROWS, BASE_ROWS):
        raise ValueError(f"Expected two unwrapped {BASE_ROWS}-row matrices, got {sizes()}.")
    model.resize_token_embeddings(BASE_IDS)
    if sizes() != (BASE_IDS, BASE_IDS):
        raise RuntimeError("Both matrices must end at the first prompt ID.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=MODEL, help="Original Hub model ID or local snapshot")
    parser.add_argument("--checkpoint", help="Local directory containing the saved tokenizer")
    parser.add_argument("--general", type=int, default=3)
    parser.add_argument("--special", type=int, default=4)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.base)
    base = AutoTokenizer.from_pretrained(args.base)
    if (config.model_type, len(base), config.vocab_size) != ("qwen2", BASE_IDS, BASE_ROWS):
        raise ValueError("Expected the original Qwen2.5-7B-Instruct tokenizer and config.")
    names = marker_names(args.general, args.special)
    if args.checkpoint:
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        saved = tokenizer.get_vocab()
        if any(saved.get(word) != index for word, index in base.get_vocab().items()):
            raise ValueError("Checkpoint and base tokenizer disagree on existing IDs.")
    else:
        tokenizer = base
        if tokenizer.add_tokens(names) != len(names):
            raise ValueError("Some markers already exist in the base tokenizer.")

    ids = check_ids(tokenizer, names)
    print(f"Base tokenizer: {BASE_IDS} IDs, model: {config.vocab_size} rows")
    print(f"Unmodified loader offset: {config.vocab_size - ids[0]} rows")
    print(f"Prompt IDs: {ids[0]}..{ids[-1]} ({len(ids)} markers)")
    print(f"Expected logits width after alignment: {len(tokenizer)}")
    print("Tokenizer check passed. Model weights were not loaded or changed.")


if __name__ == "__main__":
    main()
