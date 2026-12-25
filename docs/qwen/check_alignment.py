"""Check Qwen2.5-7B-Instruct prompt IDs without downloading model weights."""

import argparse

from transformers import AutoConfig, AutoTokenizer


# Support both direct execution and module imports.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.qwen_alignment import BASE_IDS, BASE_ROWS, MODEL, check_ids, align_base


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
