# Third-party notices

## EvalPlus

The Windows evaluation wrapper in `experience_graph/runner.py` adapts comparison logic from [EvalPlus](https://github.com/evalplus/evalplus/blob/master/evalplus/eval/__init__.py) to run in a Windows subprocess. EvalPlus is licensed under [Apache 2.0](licenses/Apache-2.0.txt). The upstream evaluator also carries the MIT license for its OpenAI HumanEval portions.

Copyright (c) OpenAI (https://openai.com)

## ReasoningBank

The memory prompts in `experience_graph/prompt.py` adapt [ReasoningBank's WebArena prompts](https://github.com/google-research/reasoning-bank/blob/main/WebArena/prompts/memory_instruction.py) to EXG's task and feedback format. The upstream prompts are licensed under [Apache 2.0](licenses/Apache-2.0.txt).

Copyright 2026 Google LLC

## A-MEM

The metadata and link-evolution prompts in `experience_graph/prompt.py` adapt [A-MEM](https://github.com/agiresearch/A-mem/blob/main/agentic_memory/memory_system.py) to EXG's note format. The upstream project is MIT-licensed.

Copyright (c) 2025 AGI Research

## MIT terms for the notices above

The license terms in [LICENSE](LICENSE) also apply to the MIT-licensed portions identified above with their respective copyright notices.
