"""Run the repository's train/eval entry points on the INT8 Qwen backbone."""
import runpy
import sys

import bitsandbytes as bnb
import torch
from model import load_model
from model.qwen_alignment import BASE_IDS, BASE_ROWS


def align_int8(model, prompt_ids, n_tokens):
    # bitsandbytes quantizes the transformer blocks but leaves both ends dense.
    inp, out = model.get_input_embeddings(), model.get_output_embeddings()
    if (model.config.model_type != "qwen2" or not model.is_loaded_in_8bit
            or type(inp) is not torch.nn.Embedding or type(out) is not torch.nn.Linear
            or prompt_ids != list(range(BASE_IDS, BASE_IDS + n_tokens))):
        raise ValueError("Expected Qwen2 INT8 with dense embeddings and aligned markers")
    for layer in (inp, out):
        if not layer.weight.is_floating_point() or layer.weight.shape[0] != BASE_ROWS:
            raise ValueError("Unexpected Qwen vocabulary weights")
    # PEFT 0.12 still reads this flag, removed from bitsandbytes 0.48.
    for layer in model.modules():
        if isinstance(layer, bnb.nn.Linear8bitLt):
            layer.state.memory_efficient_backward = False
    model.resize_token_embeddings(BASE_IDS)
    assert model.get_input_embeddings().weight.shape[0] == BASE_IDS
    assert model.get_output_embeddings().weight.shape[0] == BASE_IDS


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode not in ("train", "eval"):
        raise SystemExit("Specify train or eval")
    load_model.align_base = align_int8
    runpy.run_module(mode, run_name="__main__", alter_sys=True)
