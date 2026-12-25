# Evaluation and scoring

Accuracy is the number of correct predictions divided by the number of predictions scored. Each occurrence of a sampled question counts once. If the reference answer is valid but the model's answer cannot be parsed, it counts as incorrect.

## Counts per model

These counts come from the [November 2024 prediction files](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/tree/e8bf32a24a9aa1164fd949560de4fa1c6994bd6a/save_data) for Llama 2 7B, Llama 3.1 8B, and Qwen2.5 7B. The StrategyQA and CommonsenseQA counts differ from those in [Appendix C.1](https://aclanthology.org/2025.acl-long.84.pdf#page=15).

| Dataset | Input questions | Predictions scored | Distinct questions scored |
| --- | ---: | ---: | ---: |
| StrategyQA | 687 | 686 | 686 |
| CommonsenseQA | 1,221 | 1,200 | 781 |
| TruthfulQA | 164 | 164 | 164 |

- **StrategyQA.** The [preprocessor](../../load_data/preprocess.py) skipped one question with an empty reasoning trace before scoring.
- **CommonsenseQA.** The [evaluation script](../../eval.py) sampled 1,200 times **with replacement** from the 1,221-question validation split using Python’s `random.choices` with seed 42. All three models received the same sequence. Repeated questions contribute more than once to accuracy.
- **TruthfulQA.** The [data preparation script](../../load_data/data_agent.py) reserved the last 164 of 817 questions for evaluation. All 164 were scored.

## Interpreting the scores

We used **`eval.py`** to compute the scores reported for our method in Table 1, while the training curves in Appendix D.2 show `eval_acc` computed by the trainer’s built-in evaluation loop using its own sampling and generation settings.

Training-time evaluation is used to monitor model performance throughout fine-tuning and guide checkpoint selection. Standalone evaluation independently assesses saved checkpoints using configurable evaluation sample sizes and generation parameters.

## Training data for the LoRA baseline

For the LoRA baseline in Table 1, we used the original benchmark datasets with simple reasoning steps generated through self-distillation or GPT-4o-mini. This baseline did not use our proposed memory–reasoning annotated training data.
