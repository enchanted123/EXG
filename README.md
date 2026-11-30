# EXG: Self-Evolving Agents with Experience Graphs

**KDD 2027** · [Full preprint on arXiv](https://arxiv.org/abs/2605.17721) · [Citation](#citation)

EXG gives an LLM agent a memory of its own attempts. It stores successful and failed attempts as cases, links related cases and repairs, and retrieves them as hints for later tasks. The graph can grow during evaluation or be frozen and reused on held-out tasks. Model weights stay fixed.

![EXG converts evaluated attempts into linked cases and retrieves them as hints for subsequent tasks.](assets/overview.png)

## Quick start

Clone the repository and install its Python dependencies.

```bash
git clone https://github.com/enchanted123/EXG.git
cd EXG/experience_graph
python -m pip install -r requirements.txt
```

Choose one model backend below. Both examples run EXG on five HumanEval tasks and record the results locally. The first graph run may download the default sentence embedding model. For code-generation benchmarks, use an isolated environment because the evaluator runs model-generated Python as a local subprocess.

### Option 1. Local Ollama

Install and start [Ollama](https://ollama.com/download), then download a model and run the evaluation. EXG connects to `http://localhost:11434` by default. Set `OLLAMA_BASE_URL` if your server listens on another address.

```bash
ollama pull qwen3:8b
LLM_PROVIDER=ollama MODEL_NAME=qwen3:8b DATASET=humaneval \
  HUMANEVAL_MAX_TASKS=5 EXG_GROUPS=ours python experiment_online_all.py
```

<details>
<summary>PowerShell</summary>

```powershell
ollama pull qwen3:8b
$env:LLM_PROVIDER = "ollama"
$env:MODEL_NAME = "qwen3:8b"
$env:DATASET = "humaneval"
$env:HUMANEVAL_MAX_TASKS = "5"
$env:EXG_GROUPS = "ours"
python experiment_online_all.py
```

</details>

### Option 2. OpenAI-compatible API

Use your provider's API base URL and model ID. Enter your API key when prompted. The client appends the chat completions route to the base URL, so use the provider's API root, including `/v1` if required.

```bash
export LLM_PROVIDER=openai
read -r -p "API base URL: " OPENAI_BASE_URL
read -r -p "Model ID: " MODEL_NAME
read -r -s -p "API key: " OPENAI_API_KEY
printf '\n'
export OPENAI_BASE_URL MODEL_NAME OPENAI_API_KEY

DATASET=humaneval HUMANEVAL_MAX_TASKS=5 EXG_GROUPS=ours python experiment_online_all.py
```

<details>
<summary>PowerShell 7</summary>

```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_BASE_URL = Read-Host "API base URL"
$env:MODEL_NAME = Read-Host "Model ID"
$env:OPENAI_API_KEY = Read-Host "API key" -MaskInput
$env:DATASET = "humaneval"
$env:HUMANEVAL_MAX_TASKS = "5"
$env:EXG_GROUPS = "ours"
python experiment_online_all.py
```

</details>

## Evaluation

Run the scripts from `experience_graph/` with the backend configured.

| Entry point | Purpose |
| --- | --- |
| `experiment_online_all.py` | Build and query memory as the task stream progresses. Set `EXG_GROUPS=No-Memory,ours` for a comparison with the no-memory baseline. |
| `experiment_offline_all.py` | Collect experience, freeze the graph, and evaluate on held-out tasks. |
| `experiment_online_all_ablation.py` | Evaluate the contribution of similarity edges, repair edges, and task anchors. |

<img src="assets/offline-reuse.png" alt="Offline EXG retrieves and reranks hints from a frozen experience graph for a held-out task." width="580">

Online evaluation supports `humaneval`, `evalplus`, `hotpotqa`, `musique`, and `alfworld`. See [`config.py`](experience_graph/config.py) for dataset and model settings.

For ALFWorld, set `DATASET=alfworld` and `ALFWORLD_SPLIT=train` to use the public [ALFWorld v5 trajectories](https://huggingface.co/datasets/u-10bei/sft_alfworld_trajectory_dataset_v5), or set `ALFWORLD_PATH` to a local trajectory file. The runner generates a full action sequence and checks its structure.

Runs save per-attempt records, aggregate metrics, and run manifests. By default, online output goes to `runs/online_eval_<dataset>/` relative to the working directory. Set `RUN_DIR_EVAL` to change it.

## Citation

If you use EXG in your research, please cite the KDD 2027 paper.

```bibtex
@inproceedings{jin2027exg,
  title     = {{EXG}: Self-Evolving Agents with Experience Graphs},
  author    = {Jin, Yuxin and Zhang, Siyuan and Wang, Hanchen and Qin, Lu and Zhang, Ying and Zhang, Wenjie},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871287},
  url       = {https://doi.org/10.1145/3862868.3871287}
}
```

## License

EXG's original software is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for adapted components.

The images in `assets/` are Figures 1 and 3 from the [KDD 2027 paper](https://doi.org/10.1145/3862868.3871287), © 2027 by the authors, rendered as PNGs. They are licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
