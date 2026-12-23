# Future Direction: Reinforcement Learning for Memory and Reasoning

One direction for future work is to use reinforcement learning to teach a model when to recall facts and when to draw inferences. After supervised fine-tuning, we could use Group Relative Policy Optimization (GRPO) to compare multiple responses to the same question. Beyond final answer accuracy, we could reward factual support for memory steps and logical consistency in reasoning steps.

An open question is whether this feedback improves the model’s ability to distinguish recall from reasoning. We could test this by comparing against an answer-only reward and evaluating both step quality and final answer accuracy on held-out questions.
