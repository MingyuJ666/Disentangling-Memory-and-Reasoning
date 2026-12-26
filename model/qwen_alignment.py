MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE_IDS = 151665
BASE_ROWS = 152064


def check_ids(tokenizer, names, base_ids=BASE_IDS):
    """Use the same check after training-time registration or checkpoint reload."""
    ids = tokenizer.convert_tokens_to_ids(names)
    end = base_ids + len(names)
    if not names or len(tokenizer) != end or ids != list(range(base_ids, end)):
        raise ValueError("Check the base tokenizer, marker count and insertion order.")
    for name, index in zip(names, ids):
        if tokenizer.encode(name, add_special_tokens=False) != [index]:
            raise ValueError(f"{name} does not encode as a single ID.")
    return ids


def align_base(model, prompt_ids, n_tokens):
    """Align Qwen prompt IDs before wrapping the dense embedding layers."""
    int8 = getattr(model, "is_loaded_in_8bit", False)
    if model.config.model_type != "qwen2" or (getattr(model, "is_quantized", False) and not int8):
        raise ValueError("Use a dense or INT8 Qwen2.5-7B-Instruct base.")
    if n_tokens < 1 or prompt_ids != list(range(BASE_IDS, BASE_IDS + n_tokens)):
        raise ValueError("Pass the checked prompt IDs in training order.")

    def sizes():
        return (model.get_input_embeddings().weight.shape[0],
                model.get_output_embeddings().weight.shape[0])

    if sizes() != (BASE_ROWS, BASE_ROWS):
        raise ValueError(f"Expected two unwrapped {BASE_ROWS}-row matrices, got {sizes()}.")
    if int8:
        _prepare_int8(model)
    model.resize_token_embeddings(BASE_IDS)
    if sizes() != (BASE_IDS, BASE_IDS):
        raise RuntimeError("Both matrices must end at the first prompt ID.")


def _prepare_int8(model):
    import bitsandbytes as bnb
    import torch

    inp, out = model.get_input_embeddings(), model.get_output_embeddings()
    if (type(inp) is not torch.nn.Embedding or type(out) is not torch.nn.Linear
            or not all(layer.weight.is_floating_point() for layer in (inp, out))):
        raise ValueError("Expected dense Qwen input and output embeddings.")
    # PEFT 0.12 reads this flag, which bitsandbytes 0.48 removed.
    for layer in model.modules():
        if isinstance(layer, bnb.nn.Linear8bitLt):
            layer.state.memory_efficient_backward = False
