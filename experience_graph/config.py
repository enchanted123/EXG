"""Centralized runtime configuration loaded from environment variables.

This module intentionally keeps backward-compatible variable names so existing
callers can continue using `config.<NAME>` without any code changes.
"""

import os
from pathlib import Path
from typing import List


def _load_local_env() -> None:
    """
    Load repo-local runtime secrets/config from .env.local without overwriting
    explicitly exported environment variables.
    """
    env_path = Path(__file__).resolve().parents[1] / ".env.local"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_local_env()


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return bool(int(os.getenv(name, "1" if default else "0")))


# ============================================================
# Provider: OpenAI-compatible / Ollama
# ============================================================
LLM_PROVIDER = _env_str("LLM_PROVIDER", "openai").strip().lower()
# Select credentials from the same setting family as the endpoint.
BASE_URL = _env_str("OPENAI_BASE_URL", "").strip()
if BASE_URL:
    DASHSCOPE_API_KEY = _env_str("OPENAI_API_KEY", "").strip()
else:
    BASE_URL = _env_str("DASHSCOPE_BASE_URL", "").strip()
    DASHSCOPE_API_KEY = _env_str("DASHSCOPE_API_KEY", "").strip()
MODEL_NAME = _env_str("MODEL_NAME", "qwen3:8b" if LLM_PROVIDER == "ollama" else "").strip()
OLLAMA_BASE_URL = _env_str("OLLAMA_BASE_URL", _env_str("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
OLLAMA_THINK = _env_bool("OLLAMA_THINK", False)
# Negative disables request seeding. Non-negative values are combined with a
# hash of the full messages so each distinct prompt has a stable Ollama seed.
OLLAMA_SEED = _env_int("OLLAMA_SEED", -1)
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 300.0)
LLM_HTTP_RETRIES = _env_int("LLM_HTTP_RETRIES", 3)
LLM_RETRY_SLEEP_SECONDS = _env_float("LLM_RETRY_SLEEP_SECONDS", 5.0)
# Optional OpenAI-compatible reasoning control. Leave empty for providers that
# do not support it; Ollama's /v1 API accepts "none" to disable thinking.
OPENAI_REASONING_EFFORT = _env_str("OPENAI_REASONING_EFFORT", "").strip().lower()


# ============================================================
# Generation controls
# ============================================================
TEMPERATURE = _env_float("TEMPERATURE", 0.2)
TOP_P = _env_float("TOP_P", 0.95)
MAX_OUTPUT_TOKENS = _env_int("MAX_OUTPUT_TOKENS", 800)


# ============================================================
# Experiment / retry
# ============================================================
ALLOW_RETRY = _env_bool("ALLOW_RETRY", True)
MAX_TRIES = _env_int("MAX_TRIES", 2)  # 1-shot + 1 retry
OFFLINE_TRAIN_RATIO = _env_float("OFFLINE_TRAIN_RATIO", 0.7)


# ============================================================
# Retrieval: embedding + graph expansion
# ============================================================
TOPK = _env_int("TOPK", 10)
EMBED_MODEL = _env_str("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_LOCAL_FIRST = _env_bool("EMBED_LOCAL_FIRST", True)
EMBED_ALLOW_DOWNLOAD = _env_bool("EMBED_ALLOW_DOWNLOAD", True)
EMBED_LOCAL_FILES_ONLY = _env_bool("EMBED_LOCAL_FILES_ONLY", False)  # strict local override
SIM_HOP1_K = _env_int("SIM_HOP1_K", 5)           # 1-hop neighbors per seed
SIM_MAX_TOTAL = _env_int("SIM_MAX_TOTAL", 30)    # cap after expansion
FIX_MAX_TOTAL = _env_int("FIX_MAX_TOTAL", 10)    # max fixed_by targets kept
ANCHOR_MAX_CASES = _env_int("ANCHOR_MAX_CASES", 1)
SIM_BRIDGE_K = _env_int("SIM_BRIDGE_K", 5)       # anchor -> similar_to bridge fanout
CANDIDATE_CAP_TOTAL = _env_int("CANDIDATE_CAP_TOTAL", 30)


# ============================================================
# Runner / hint construction
# ============================================================
TIMEOUT_SECONDS = _env_float("TIMEOUT_SECONDS", 3.0)  # per-task execution timeout
HINT_MAX_ITEMS = _env_int("HINT_MAX_ITEMS", 5)
FIX_MAX_DIFF_LINES = _env_int("FIX_MAX_DIFF_LINES", 80)
MAX_FIX_SRC = _env_int("MAX_FIX_SRC", 1)
INCLUDE_FIX_DST = _env_bool("INCLUDE_FIX_DST", False)

# ============================================================
# Debug / misc
# ============================================================
DEBUG_RETRIEVAL = _env_bool("DEBUG_RETRIEVAL", False)
PERSIST_GRAPH = _env_bool("PERSIST_GRAPH", True)


# ============================================================
# Dataset & run directories
# ============================================================
DATASET = _env_str("DATASET", "humaneval").strip().lower()
if DATASET in ("humanevalplus", "human_eval_plus", "human-eval-plus"):
    DATASET = "evalplus"

RUN_DIR_EVAL = _env_str("RUN_DIR_EVAL", f"runs/online_eval_{DATASET}")
RUN_ID = _env_str("RUN_ID", "")  # if empty, script will use timestamp


# HumanEval / EvalPlus config
HUMANEVAL_MAX_TASKS = _env_int("HUMANEVAL_MAX_TASKS", 0)  # 0 = no truncation
EVALPLUS_PATH = _env_str("EVALPLUS_PATH", _env_str("HUMAN_EVAL_PLUS_PATH", ""))
EVALPLUS_MAX_TASKS = _env_int("EVALPLUS_MAX_TASKS", 0)  # 0 = no truncation

# HotpotQA config
HOTPOTQA_SPLIT = _env_str("HOTPOTQA_SPLIT", "validation")  # validation | test
HOTPOTQA_MAX_TASKS = _env_int("HOTPOTQA_MAX_TASKS", 0)     # 0 = no truncation

# MuSiQue config
MUSIQUE_SPLIT = _env_str("MUSIQUE_SPLIT", "validation")  # train | validation
MUSIQUE_PATH = _env_str("MUSIQUE_PATH", "")
MUSIQUE_HF_DATASET = _env_str("MUSIQUE_HF_DATASET", "dgslibisey/MuSiQue")
MUSIQUE_MAX_TASKS = _env_int("MUSIQUE_MAX_TASKS", 0)  # 0 = no truncation

# ALFWorld trajectory-generation config
ALFWORLD_SPLIT = _env_str("ALFWORLD_SPLIT", "eval_out_of_distribution")
ALFWORLD_PATH = _env_str("ALFWORLD_PATH", "")
# Public synthetic trajectory source used by the existing local ALFWorld files.
# It contains 417 examples per type, so a 500-per-type experiment must point
# ALFWORLD_PATH at a larger, explicitly curated export.
ALFWORLD_HF_DATASET = _env_str(
    "ALFWORLD_HF_DATASET", "u-10bei/sft_alfworld_trajectory_dataset_v5"
)
ALFWORLD_HF_SUBSET = _env_str("ALFWORLD_HF_SUBSET", "")
ALFWORLD_ALLOW_ONLINE = _env_bool("ALFWORLD_ALLOW_ONLINE", True)
ALFWORLD_MAX_TASKS = _env_int("ALFWORLD_MAX_TASKS", 0)  # 0 = no truncation
# Optional single-type stream. Filtering happens before ALFWORLD_MAX_TASKS so
# each independent EXG can receive (for example) 500 pick_and_place tasks.
ALFWORLD_TASK_TYPE = _env_str("ALFWORLD_TASK_TYPE", "")
# ``public_structural`` evaluates public goal structure and tracks the predicted
# current location/container state step by step. It never treats a visit to an
# old receptacle as satisfying a later interaction there.
# ``dataset_grounded`` additionally requires take sources supported by a stored
# successful source trajectory. It is a conservative diagnostic because the
# offline trace may not enumerate every valid source; failed source trajectories
# are filtered out in this mode.
# ``successful_structural`` optionally filters to successful source rows while
# retaining the same reference-independent structural judge. The primary v5
# experiment uses ``public_structural`` and all 2,502 task instances.
# Neither mode is simulator success. Use a real ALFWorld environment for that.
# ``legacy_reference`` is retained only for backward-compatibility diagnostics;
# its model-visible feedback is still sanitized.
ALFWORLD_JUDGE_MODE = _env_str("ALFWORLD_JUDGE_MODE", "public_structural")


# ============================================================
# Multi-seed / logging / similarity scoring
# ============================================================
SEEDS = _env_str("SEEDS", "6")  # explicit seed list like "0,1,2"
BASE_SEED = _env_int("BASE_SEED", 0)
N_RUNS = _env_int("N_RUNS", 1)
CURVE_EVERY = _env_int("CURVE_EVERY", 20)
TOPK_SIM = _env_int("TOPK_SIM", 10)
SIM_ALPHA = _env_float("SIM_ALPHA", 0.8)
SIM_EPS = _env_float("SIM_EPS", 1e-6)


def parse_seeds_from_env(default_seeds: str = "0", default_base_seed: int = 0, default_n_runs: int = 1) -> List[int]:
    seeds_raw = (os.getenv("SEEDS") or str(default_seeds)).strip()
    if seeds_raw:
        out: List[int] = []
        for part in seeds_raw.replace(";", ",").split(","):
            part = part.strip()
            if part:
                out.append(int(part))
        return out if out else [0]
    base = int(os.getenv("BASE_SEED", str(default_base_seed)))
    n_runs = int(os.getenv("N_RUNS", str(default_n_runs)))
    return [base + i for i in range(max(n_runs, 1))]
