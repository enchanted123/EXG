from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import gzip
import json
import os
import re


# ============================================================
# Shared helpers
# ============================================================
def _read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffixes = [s.lower() for s in path.suffixes]
    is_gz = suffixes[-1:] == [".gz"]
    logical_suffix = suffixes[-2] if is_gz and len(suffixes) >= 2 else path.suffix.lower()

    opener = gzip.open if is_gz else open
    mode = "rt" if is_gz else "r"

    if logical_suffix == ".jsonl":
        items: List[Dict[str, Any]] = []
        with opener(path, mode, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        items.append(obj)
        return items

    if logical_suffix == ".json":
        with opener(path, mode, encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ("test", "validation", "dev", "train", "data"):
                rows = obj.get(key)
                if isinstance(rows, list):
                    return [x for x in rows if isinstance(x, dict)]
            if all(isinstance(v, dict) for v in obj.values()):
                rows = []
                for task_id, row in obj.items():
                    row = dict(row)
                    row.setdefault("task_id", task_id)
                    rows.append(row)
                return rows
        raise ValueError(f"Unrecognized JSON structure in {path}")

    raise ValueError(f"Unsupported file type: {path}")


def _apply_limit(items: Iterable[Tuple[str, Dict[str, Any]]], limit: int) -> Dict[str, Any]:
    problems: Dict[str, Any] = {}
    for idx, (task_id, problem) in enumerate(items):
        if limit and idx >= limit:
            break
        problems[task_id] = problem
    return problems


def _config_int(name: str, default: int = 0) -> int:
    try:
        import config

        value = getattr(config, name, default)
    except Exception:
        value = os.getenv(name, str(default))
    return int(value or 0)


def _config_str(name: str, default: str = "") -> str:
    try:
        import config

        value = getattr(config, name, default)
    except Exception:
        value = os.getenv(name, default)
    return str(value or "")


def _env_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def iter_task_ids(problems: Dict[str, Any]) -> List[str]:
    return list(problems.keys())


# ============================================================
# HumanEval
# ============================================================
def load_humaneval() -> Dict[str, Any]:
    """Load the original HumanEval benchmark."""
    try:
        from human_eval.data import read_problems
    except ImportError as e:
        raise RuntimeError(
            "HumanEval requires the 'human-eval' package. Install it with: pip install human-eval"
        ) from e

    raw = read_problems()
    limit = _config_int("HUMANEVAL_MAX_TASKS", 0)

    def _items():
        for task_id, problem in raw.items():
            p = dict(problem)
            p.setdefault("task_id", task_id)
            p["dataset"] = "humaneval"
            yield task_id, p

    return _apply_limit(_items(), limit)


# ============================================================
# EvalPlus / HumanEval+
# ============================================================
def _load_evalplus_from_local(path: Path) -> Dict[str, Any]:
    rows = _read_json_or_jsonl(path)
    limit = _config_int("EVALPLUS_MAX_TASKS", 0)

    def _items():
        for idx, row in enumerate(rows):
            task_id = str(row.get("task_id") or f"HumanEvalPlus/{idx}")
            p = dict(row)
            p.setdefault("task_id", task_id)
            p["dataset"] = "evalplus"
            yield task_id, p

    return _apply_limit(_items(), limit)


def load_evalplus() -> Dict[str, Any]:
    """
    Load HumanEval+ / EvalPlus problems.

    Preferred source order:
      1. EVALPLUS_PATH or HUMAN_EVAL_PLUS_PATH local json/jsonl/jsonl.gz file.
      2. Common local filenames under the current working directory.
      3. evalplus.data.get_human_eval_plus().
    """
    path_raw = _config_str("EVALPLUS_PATH") or _config_str("HUMAN_EVAL_PLUS_PATH")
    if path_raw:
        return _load_evalplus_from_local(Path(path_raw))

    for cand in (
        Path.cwd() / "data.jsonl.gz",
        Path.cwd() / "data" / "humaneval_plus.jsonl.gz",
        Path.cwd() / "data" / "humaneval_plus.jsonl",
        Path.cwd() / "data" / "evalplus.jsonl.gz",
        Path.cwd() / "data" / "evalplus.jsonl",
    ):
        if cand.exists():
            return _load_evalplus_from_local(cand)

    try:
        from evalplus.data import get_human_eval_plus
    except ImportError as e:
        raise RuntimeError(
            "EvalPlus requires the 'evalplus' package or EVALPLUS_PATH. "
            "Install it with: pip install evalplus"
        ) from e

    raw = get_human_eval_plus()
    limit = _config_int("EVALPLUS_MAX_TASKS", 0)

    def _items():
        for task_id, problem in raw.items():
            p = dict(problem)
            p.setdefault("task_id", task_id)
            p["dataset"] = "evalplus"
            yield task_id, p

    return _apply_limit(_items(), limit)


# ============================================================
# HotpotQA
# ============================================================
def _infer_question_type(question: str) -> str:
    q = question.strip().lower()
    if q.startswith(("is ", "are ", "was ", "were ", "do ", "does ", "did ")):
        return "yesno"
    if q.startswith("who"):
        return "who"
    if q.startswith("when"):
        return "when"
    if q.startswith("where"):
        return "where"
    if q.startswith("which"):
        return "which"
    if q.startswith("how many"):
        return "how_many"
    return "other"


def _serialize_hotpot_context(context: Dict[str, Any]) -> Tuple[str, List[str]]:
    lines: List[str] = []
    titles: List[str] = []

    ctx_titles = context.get("title") or []
    ctx_sents = context.get("sentences") or []

    for title, sentences in zip(ctx_titles, ctx_sents):
        title = str(title)
        titles.append(title)
        lines.append(f"- (Title = {title})")
        for i, sent in enumerate(sentences or []):
            sent = str(sent).strip()
            if sent:
                lines.append(f"  [{i}] {sent}")

    return "\n".join(lines), titles


def load_hotpotqa(split: str = "validation") -> Dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(
            "HotpotQA requires the 'datasets' package. Install it with: pip install datasets"
        ) from e

    ds = load_dataset("hotpot_qa", "distractor", split=split)
    max_tasks = _config_int("HOTPOTQA_MAX_TASKS", 0)

    problems: Dict[str, Any] = {}
    for idx, ex in enumerate(ds):
        if max_tasks and idx >= max_tasks:
            break

        task_id = f"HotpotQA/{split}/{idx}"
        question = str(ex["question"]).strip()
        context_text, context_titles = _serialize_hotpot_context(ex["context"])

        prompt = (
            "Answer the question using ONLY the provided context.\n\n"
            f"Question:\n{question}\n\n"
            f"Context:\n{context_text}"
        )

        problems[task_id] = {
            "task_id": task_id,
            "dataset": "hotpotqa",
            "prompt": prompt,
            "answer": ex["answer"],
            "meta": {
                "supporting_facts": ex.get("supporting_facts", []),
                "context_titles": context_titles,
                "question_type": _infer_question_type(question),
            },
            "_raw": ex,
        }

    return problems


# ============================================================
# MuSiQue
# ============================================================
def _serialize_musique_context(paragraphs: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    lines: List[str] = []
    titles: List[str] = []

    for p in paragraphs or []:
        title = str(p.get("title", "")).strip()
        text = str(p.get("paragraph_text") or p.get("text") or "").strip()

        if title:
            titles.append(title)
            lines.append(f"- (Title = {title})")
        if text:
            lines.append(f"  {text}")

    return "\n".join(lines), titles


def _build_musique_problem(ex: Dict[str, Any], split: str, idx: int) -> Tuple[str, Dict[str, Any]]:
    raw_id = ex.get("id", idx)
    task_id = str(ex.get("task_id") or f"MuSiQue/{split}/{raw_id}")
    question = str(ex.get("question", "")).strip()
    answer = str(ex.get("answer", "")).strip()
    paragraphs = ex.get("paragraphs") or ex.get("context") or []
    context_text, context_titles = _serialize_musique_context(paragraphs)

    prompt = (
        "Answer the question using ONLY the provided context.\n"
        "Think step-by-step to find the answer.\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context_text}\n\n"
        "Answer:"
    )

    return task_id, {
        "task_id": task_id,
        "dataset": "musique",
        "prompt": prompt,
        "answer": answer,
        "meta": {
            "question_type": _infer_question_type(question),
            "context_titles": context_titles,
            "question_decomposition": ex.get("question_decomposition", []),
        },
        "_raw": ex,
    }


def _load_musique_from_local(path: Path, split: str) -> Dict[str, Any]:
    rows = _read_json_or_jsonl(path)
    max_tasks = _config_int("MUSIQUE_MAX_TASKS", 0)
    return _apply_limit((_build_musique_problem(ex, split, idx) for idx, ex in enumerate(rows)), max_tasks)


def _musique_local_candidates(split: str) -> Tuple[Path, ...]:
    split = (split or "validation").strip().lower()
    file_split = "dev" if split in {"validation", "dev"} else split
    names = (
        f"musique_{split}.jsonl",
        f"musique_{split}.jsonl.gz",
        f"musique_{split}.json",
        "musique.jsonl",
        "musique.jsonl.gz",
        "musique.json",
        f"musique_ans_v1.0_{file_split}.jsonl",
        f"musique_ans_v1.0_{file_split}.jsonl.gz",
        f"musique_full_v1.0_{file_split}.jsonl",
        f"musique_full_v1.0_{file_split}.jsonl.gz",
    )
    roots = [Path.cwd() / "data"]
    repo_data = Path(__file__).resolve().parents[1] / "data"
    if repo_data != roots[0]:
        roots.append(repo_data)
    candidates = [root / name for root in roots for name in names]

    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--dgslibisey--MuSiQue"
    refs_main = hub_root / "refs" / "main"
    snapshot_roots: List[Path] = []
    if refs_main.exists():
        try:
            rev = refs_main.read_text(encoding="utf-8").strip()
        except OSError:
            rev = ""
        if rev:
            snapshot_roots.append(hub_root / "snapshots" / rev)
    snapshots_dir = hub_root / "snapshots"
    if snapshots_dir.exists():
        snapshot_roots.extend(sorted((p for p in snapshots_dir.iterdir() if p.is_dir()), reverse=True))

    seen = {str(p) for p in candidates}
    for root in snapshot_roots:
        for name in names:
            cand = root / name
            key = str(cand)
            if key not in seen:
                candidates.append(cand)
                seen.add(key)

    return tuple(candidates)


def _raise_musique_local_required(split: str, hf_dataset: str, flags: List[str]) -> None:
    examples = ", ".join(str(p) for p in _musique_local_candidates(split)[:6])
    flag_text = ", ".join(flags)
    raise RuntimeError(
        "MuSiQue data was not found locally, and Hugging Face offline mode is enabled "
        f"({flag_text}). Set MUSIQUE_PATH to a local .json/.jsonl/.jsonl.gz file, "
        f"place a local file such as {examples}, or unset the offline flag to allow "
        f"a one-time download from {hf_dataset!r}."
    )


def load_musique(split: str = "validation") -> Dict[str, Any]:
    path_raw = _config_str("MUSIQUE_PATH")
    if path_raw:
        return _load_musique_from_local(Path(path_raw).expanduser(), split=split)

    for cand in _musique_local_candidates(split):
        if cand.exists():
            return _load_musique_from_local(cand, split=split)

    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(
            "MuSiQue requires the 'datasets' package or MUSIQUE_PATH. Install it with: pip install datasets"
        ) from e

    hf_dataset = _config_str("MUSIQUE_HF_DATASET", "dgslibisey/MuSiQue")
    offline_flags = [
        name for name in ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE") if _env_enabled(name)
    ]

    try:
        ds = load_dataset(hf_dataset, split=split)
    except Exception as e:
        if offline_flags:
            try:
                _raise_musique_local_required(split, hf_dataset, offline_flags)
            except RuntimeError as friendly:
                raise friendly from e
        examples = ", ".join(str(p) for p in _musique_local_candidates(split)[:6])
        raise RuntimeError(
            f"Could not load MuSiQue from Hugging Face dataset {hf_dataset!r}. "
            "If this machine is offline or the Hub is unavailable, set MUSIQUE_PATH "
            f"to a local .json/.jsonl/.jsonl.gz file or place one under {examples}."
        ) from e
    max_tasks = _config_int("MUSIQUE_MAX_TASKS", 0)

    return _apply_limit((_build_musique_problem(ex, split, idx) for idx, ex in enumerate(ds)), max_tasks)


# ============================================================
# ALFWorld trajectory generation
# ============================================================
def _normalize_alfworld_actions(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        out: List[str] = []
        for x in raw:
            if isinstance(x, dict):
                step = (
                    x.get("action")
                    or x.get("cmd")
                    or x.get("command")
                    or x.get("text")
                    or x.get("value")
                )
                if step is not None and str(step).strip():
                    out.append(str(step).strip())
                continue
            s = str(x).strip()
            if s:
                out.append(s)
        return out
    if isinstance(raw, str):
        return [ln.strip() for ln in raw.splitlines() if ln.strip()]
    s = str(raw).strip()
    return [s] if s else []


def _pick_first_nonempty(ex: Dict[str, Any], keys: List[str], default: str = "") -> str:
    for key in keys:
        if key in ex and ex[key] is not None:
            text = str(ex[key]).strip()
            if text:
                return text
    return default


def _build_alfworld_prompt(instruction: str, initial_observation: str = "") -> str:
    ins = (instruction or "").strip()
    obs = (initial_observation or "").strip()

    lines = [
        "You are solving an ALFWorld household task.",
        "Return ONLY a newline-separated action sequence.",
        "Use one action per line and do not add explanations.",
        "",
        f"Task Instruction: {ins}",
    ]
    if obs:
        lines += ["", "Initial Observation:", obs]
    lines += ["", "Output the action trajectory:"]
    return "\n".join(lines)


_ALFWORLD_ACT_RE = re.compile(r"(?:^|\n)\s*Act:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _extract_alfworld_actions_from_messages(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    for msg in raw:
        if not isinstance(msg, dict):
            continue
        content = str(msg.get("content", "") or "")
        for m in _ALFWORLD_ACT_RE.finditer(content):
            step = (m.group(1) or "").strip()
            if step:
                out.append(step)
    return out


def _extract_alfworld_initial_observation_from_messages(raw: Any) -> str:
    if not isinstance(raw, list):
        return ""
    for msg in raw:
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role", "")).strip().lower() == "user":
            content = str(msg.get("content", "") or "").strip()
            if content:
                return content
    return ""


def _build_alfworld_problem(ex: Dict[str, Any], split: str, idx: int) -> Tuple[str, Dict[str, Any]]:
    metadata = ex.get("metadata") if isinstance(ex.get("metadata"), dict) else {}
    task_id = str(ex.get("task_id") or ex.get("id") or f"ALFWorld/{split}/{idx}")
    if not task_id.startswith("ALFWorld/"):
        task_id = f"ALFWorld/{split}/{task_id}"

    instruction = _pick_first_nonempty(
        ex,
        ["instruction", "task", "goal", "problem", "question", "query"],
    )
    if not instruction and metadata:
        instruction = _pick_first_nonempty(metadata, ["description", "task", "goal"])

    initial_observation = _pick_first_nonempty(
        ex,
        ["initial_observation", "observation", "obs", "init_obs", "state"],
    )
    if not initial_observation:
        initial_observation = _extract_alfworld_initial_observation_from_messages(ex.get("messages"))

    action_seq = _normalize_alfworld_actions(
        ex.get("action_seq")
        or ex.get("actions")
        or ex.get("gold_actions")
        or ex.get("reference_actions")
        or ex.get("expert_actions")
        or ex.get("plan")
        or ex.get("solution")
        or ex.get("traj")
        or ex.get("trajectory")
    )
    if not action_seq:
        action_seq = _extract_alfworld_actions_from_messages(ex.get("messages"))

    task_type = str(ex.get("task_type") or metadata.get("task_type") or "").strip().lower()
    difficulty = str(ex.get("difficulty") or metadata.get("difficulty") or "").strip().lower()
    raw_num_steps = ex.get("num_steps", metadata.get("num_steps", len(action_seq)))
    try:
        num_steps = int(raw_num_steps or 0)
    except Exception:
        num_steps = len(action_seq)

    return task_id, {
        "task_id": task_id,
        "dataset": "alfworld",
        "split": split,
        "instruction": instruction,
        "initial_observation": initial_observation,
        "prompt": _build_alfworld_prompt(instruction, initial_observation),
        "reference_actions": action_seq,
        "task_type": task_type,
        "difficulty": difficulty,
        "num_steps": num_steps,
        "meta": {
            "task_type": task_type,
            "difficulty": difficulty,
            "room_type": metadata.get("room_type", ""),
            "subgoals": metadata.get("subgoals", []),
            "trajectory_outcome": metadata.get("trajectory_outcome", ""),
            "failure_reason": metadata.get("failure_reason", ""),
        },
        "_raw": ex,
    }


def _load_alfworld_from_local(path: Path, split: str) -> Dict[str, Any]:
    rows = _read_json_or_jsonl(path)
    max_tasks = _config_int("ALFWORLD_MAX_TASKS", 0)
    task_type_filter = _config_str("ALFWORLD_TASK_TYPE", "").strip().lower()
    judge_mode = _config_str("ALFWORLD_JUDGE_MODE", "public_structural").strip().lower()
    public_goal_mode = judge_mode in {"public_structural", "structural", "open_loop"}
    grounded_mode = judge_mode in {"dataset_grounded", "recorded_source_grounded", "grounded"}
    successful_structural_mode = judge_mode in {
        "successful_structural", "success_public_structural", "v5_success_structural"
    }

    def _items():
        for idx, ex in enumerate(rows):
            if not isinstance(ex, dict):
                continue
            task_id, problem = _build_alfworld_problem(ex, split, idx)
            if task_type_filter and problem.get("task_type") != task_type_filter:
                continue
            outcome = str((problem.get("meta") or {}).get("trajectory_outcome") or "").strip().lower()
            # Grounded evaluation requires explicit positive execution
            # evidence; a missing outcome is not a successful reference.
            if (grounded_mode or successful_structural_mode) and outcome != "success":
                continue
            if problem.get("instruction") and problem.get("reference_actions"):
                yield task_id, problem

    return _apply_limit(_items(), max_tasks)


def _alfworld_local_candidates(split: str) -> Tuple[Path, ...]:
    split = (split or "eval_out_of_distribution").strip().lower()
    names = (
        f"alfworld_{split}.jsonl",
        f"alfworld_{split}.jsonl.gz",
        f"alfworld_{split}.json",
        "alfworld.jsonl",
        "alfworld.jsonl.gz",
        "alfworld.json",
        "alfworld_train_easy50.jsonl",
        "alfworld_train_easy.jsonl",
    )
    roots = [Path.cwd() / "data"]
    repo_data = Path(__file__).resolve().parents[1] / "data"
    if repo_data != roots[0]:
        roots.append(repo_data)
    return tuple(root / name for root in roots for name in names)


def _load_alfworld_from_hf(split: str) -> Dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(
            "ALFWorld online loading requires the 'datasets' package. Install it with: pip install datasets"
        ) from e

    hf_dataset = _config_str(
        "ALFWORLD_HF_DATASET", "u-10bei/sft_alfworld_trajectory_dataset_v5"
    )
    hf_subset = _config_str("ALFWORLD_HF_SUBSET", "")
    ds = load_dataset(hf_dataset, hf_subset, split=split) if hf_subset else load_dataset(hf_dataset, split=split)
    max_tasks = _config_int("ALFWORLD_MAX_TASKS", 0)
    task_type_filter = _config_str("ALFWORLD_TASK_TYPE", "").strip().lower()
    judge_mode = _config_str("ALFWORLD_JUDGE_MODE", "public_structural").strip().lower()
    public_goal_mode = judge_mode in {"public_structural", "structural", "open_loop"}
    grounded_mode = judge_mode in {"dataset_grounded", "recorded_source_grounded", "grounded"}
    successful_structural_mode = judge_mode in {
        "successful_structural", "success_public_structural", "v5_success_structural"
    }

    def _items():
        kept = 0
        for idx, ex in enumerate(ds):
            row = dict(ex)
            task_id, problem = _build_alfworld_problem(row, split, idx)
            if task_type_filter and problem.get("task_type") != task_type_filter:
                continue
            outcome = str((problem.get("meta") or {}).get("trajectory_outcome") or "").strip().lower()
            if (grounded_mode or successful_structural_mode) and outcome != "success":
                continue
            if not public_goal_mode and not grounded_mode and outcome and outcome != "success":
                continue
            if problem.get("instruction") and problem.get("reference_actions"):
                yield task_id, problem
                kept += 1
            if max_tasks and kept >= max_tasks:
                break

    return _apply_limit(_items(), max_tasks)


def load_alfworld(split: str = "eval_out_of_distribution") -> Dict[str, Any]:
    path_raw = _config_str("ALFWORLD_PATH")
    if path_raw:
        return _load_alfworld_from_local(Path(path_raw).expanduser(), split=split)

    for cand in _alfworld_local_candidates(split):
        if cand.exists():
            return _load_alfworld_from_local(cand, split=split)

    offline_flags = [
        name for name in ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE") if _env_enabled(name)
    ]
    allow_online = _config_str("ALFWORLD_ALLOW_ONLINE", "1").strip().lower() not in {"0", "false", "no", "off"}
    if allow_online and not offline_flags:
        return _load_alfworld_from_hf(split=split)

    examples = ", ".join(str(p) for p in _alfworld_local_candidates(split)[:6])
    raise FileNotFoundError(
        "ALFWorld data not found. Set ALFWORLD_PATH to a .json/.jsonl/.jsonl.gz file "
        f"or place a local file such as {examples}. Expected fields: instruction + "
        "action_seq/actions/reference_actions, with optional task_id, initial_observation, task_type."
    )


# ============================================================
# Unified entry
# ============================================================


SUPPORTED_DATASETS = ("humaneval", "evalplus", "hotpotqa", "musique", "alfworld")

DATASET_ALIASES = {
    "humanevalplus": "evalplus",
    "human_eval_plus": "evalplus",
    "human-eval-plus": "evalplus",
}

def resolve_dataset(dataset_raw: str) -> str:
    ds = (dataset_raw or "humaneval").strip().lower()
    ds = DATASET_ALIASES.get(ds, ds)
    if ds not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unknown DATASET={ds}. Expected one of {SUPPORTED_DATASETS}."
        )
    return ds

def load_problems(dataset: str, config_module=None) -> Dict[str, Any]:
    """Load a supported benchmark using the shared configuration."""
    if config_module is None:
        import config as config_module
    ds = resolve_dataset(dataset)
    if ds == "humaneval":
        return load_humaneval()
    if ds == "evalplus":
        return load_evalplus()
    if ds == "hotpotqa":
        split = os.getenv("HOTPOTQA_SPLIT", getattr(config_module, "HOTPOTQA_SPLIT", "validation"))
        return load_hotpotqa(split=split)
    if ds == "musique":
        split = os.getenv("MUSIQUE_SPLIT", getattr(config_module, "MUSIQUE_SPLIT", "validation"))
        return load_musique(split=split)

    split = os.getenv("ALFWORLD_SPLIT", getattr(config_module, "ALFWORLD_SPLIT", "eval_out_of_distribution"))
    return load_alfworld(split=split)
