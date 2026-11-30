import os
import json
import time
import random
from typing import Dict, Any, List, Tuple, Optional
from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

import config
from dataset import iter_task_ids
from llm_client import chat_completion
from logger import append_jsonl, now_ts
from config import parse_seeds_from_env
from dataset import resolve_dataset, load_problems as load_problems_for_dataset
from runner import run_problem_for_dataset

import graph_store
from index import FaissIndex, load_embedding_model
from case_builder import make_case, unified_diff

from retriever import (
    build_maps,
    build_candidates_with_anchor,
    make_fixed_by_hint,
)

from prompt import (
    build_messages,
    build_reflection_messages,
    format_reflection_as_hint,
)

# ============================================================
# Original offline benchmark selection
# ============================================================
DATASET = resolve_dataset(os.getenv("DATASET", getattr(config, "DATASET", "humaneval")))
OFFLINE_DATASETS = ("humaneval", "evalplus", "hotpotqa", "musique")
if DATASET not in OFFLINE_DATASETS:
    raise ValueError(f"Offline evaluation supports {OFFLINE_DATASETS}; use the online entry for {DATASET}.")
setattr(config, "DATASET", DATASET)

def load_problems() -> Dict[str, Any]:
    return load_problems_for_dataset(DATASET, config)

def run_problem(problem: Dict[str, Any], code: str) -> Dict[str, Any]:
    return run_problem_for_dataset(DATASET, problem, code)

# ============================================================
# Run dirs
# ============================================================
DEFAULT_RUN_DIR = f"runs/offline_eval_{DATASET}"
RUN_DIR = os.getenv("RUN_DIR_EVAL", DEFAULT_RUN_DIR)
os.makedirs(RUN_DIR, exist_ok=True)

RUN_ID = os.getenv("RUN_ID", str(int(time.time())))

# logs
SPLIT_PATH = os.path.join(RUN_DIR, f"split_{RUN_ID}.json")

TRAIN_LOG_EXPEL = os.path.join(RUN_DIR, f"train_traj_expel_{RUN_ID}.jsonl")
TRAIN_LOG_OURS  = os.path.join(RUN_DIR, f"train_traj_ours_{RUN_ID}.jsonl")

TEST_TRIALS_EXPEL = os.path.join(RUN_DIR, f"test_trials_expel_{RUN_ID}.jsonl")
TEST_TRIALS_OURS  = os.path.join(RUN_DIR, f"test_trials_ours_{RUN_ID}.jsonl")

METRICS_PATH = os.path.join(RUN_DIR, f"metrics_expel_vs_ours_{RUN_ID}.json")

# train artifacts
TRAIN_DIR_EXPEL = os.path.join(RUN_DIR, f"train_build_expel_{RUN_ID}")
TRAIN_DIR_OURS  = os.path.join(RUN_DIR, f"train_build_ours_{RUN_ID}")
os.makedirs(TRAIN_DIR_EXPEL, exist_ok=True)
os.makedirs(TRAIN_DIR_OURS, exist_ok=True)


def _set_run_paths(run_id: str):
    """Reset all run-scoped paths and dirs (for seed loops)."""
    global RUN_ID, SPLIT_PATH, TRAIN_LOG_EXPEL, TRAIN_LOG_OURS, TEST_TRIALS_EXPEL, TEST_TRIALS_OURS
    global METRICS_PATH, TRAIN_DIR_EXPEL, TRAIN_DIR_OURS

    RUN_ID = run_id

    SPLIT_PATH = os.path.join(RUN_DIR, f"split_{RUN_ID}.json")

    TRAIN_LOG_EXPEL = os.path.join(RUN_DIR, f"train_traj_expel_{RUN_ID}.jsonl")
    TRAIN_LOG_OURS  = os.path.join(RUN_DIR, f"train_traj_ours_{RUN_ID}.jsonl")

    TEST_TRIALS_EXPEL = os.path.join(RUN_DIR, f"test_trials_expel_{RUN_ID}.jsonl")
    TEST_TRIALS_OURS  = os.path.join(RUN_DIR, f"test_trials_ours_{RUN_ID}.jsonl")

    METRICS_PATH = os.path.join(RUN_DIR, f"metrics_expel_vs_ours_{RUN_ID}.json")

    TRAIN_DIR_EXPEL = os.path.join(RUN_DIR, f"train_build_expel_{RUN_ID}")
    TRAIN_DIR_OURS  = os.path.join(RUN_DIR, f"train_build_ours_{RUN_ID}")
    os.makedirs(TRAIN_DIR_EXPEL, exist_ok=True)
    os.makedirs(TRAIN_DIR_OURS, exist_ok=True)


def _parse_seeds() -> List[int]:
    return parse_seeds_from_env(
        default_seeds=getattr(config, "SEEDS", "5"),
        default_base_seed=getattr(config, "BASE_SEED", 0),
        default_n_runs=getattr(config, "N_RUNS", 1),
    )


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

# ============================================================
# Small utils
# ============================================================
def _set_graph_store_dir(run_dir_build: str):
    graph_store.RUN_DIR_BUILD = run_dir_build
    graph_store.CASES_PATH = os.path.join(run_dir_build, "cases.jsonl")
    graph_store.EDGES_FIXED_BY_PATH = os.path.join(run_dir_build, "edges_fixed_by.jsonl")
    graph_store.EDGES_SIMILAR_TO_PATH = os.path.join(run_dir_build, "edges_similar_to.jsonl")
    graph_store.TASK_NODES_PATH = os.path.join(run_dir_build, "task_nodes.jsonl")
    graph_store.EDGES_TASK_CONTAINS_PATH = os.path.join(run_dir_build, "edges_task_contains.jsonl")

def _rm_if_exists(p: str):
    if os.path.exists(p):
        os.remove(p)

def _safe_jsonl_clear(path: str):
    _rm_if_exists(path)

def _truncate(s: str, n: int = 2000) -> str:
    s = s or ""
    return s[:n]

def _case_text_from_case(c: Dict[str, Any]) -> str:
    # consistent with your retrieval: primarily prompt
    prompt = (c.get("prompt") or "").strip()
    if prompt:
        return prompt
    return (f"{c.get('task_id','')}\n{c.get('failure_signature') or ''}").strip()

def _init_metrics(name: str) -> Dict[str, Any]:
    return {
        "group": name,
        "run_id": RUN_ID,
        "dataset": DATASET,
        "n": 0,
        "pass_at_1": 0,
        "pass_at_2": 0,
        "avg_attempts": 0.0,
        "avg_time_ms": 0.0,
        "avg_retrieval_ms": 0.0,
        "avg_gen_ms": 0.0,
        "avg_extra_llm_ms": 0.0,  # reflection + offline insight
        "llm_calls_gen": 0,
        "llm_calls_extra": 0,
        "sum_input_tokens": 0,
        "sum_output_tokens": 0,
        "sum_extra_input_tokens": 0,
        "sum_extra_output_tokens": 0,
        "sum_total_input_tokens": 0,
        "sum_total_output_tokens": 0,
        "retry_used_tasks": 0,
        "retry_success_tasks": 0,
    }

def _finalize(m: Dict[str, Any]) -> Dict[str, Any]:
    n = max(int(m["n"]), 1)
    for k in ["pass_at_1", "pass_at_2"]:
        m[k] /= n
    for k in ["avg_attempts", "avg_time_ms", "avg_retrieval_ms", "avg_gen_ms", "avg_extra_llm_ms"]:
        m[k] /= n
    return m

def _format_insights_block(tag: str, insights: List[str], max_items: int = 5) -> str:
    items = [s.strip() for s in (insights or []) if s and s.strip()][:max_items]
    if not items:
        return ""
    return f"{tag} INSIGHTS:\n" + "\n".join([f"- {s}" for s in items])

# ============================================================
# ExpeL: online train collection (Reflexion only)
# Also persist successful cases for case-level retrieval.
# ============================================================
def collect_train_expel(
    problems: Dict[str, Any],
    train_ids: List[str],
    train_epochs: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """
    ExpeL train:
      - attempt1
      - if fail: reflection once, attempt2 inject reflection hint
      - persist ALL cases (attempt-level) in TRAIN_DIR_EXPEL for later similarity retrieval,
        but test-time case-level retrieval uses only golden cases.
    """
    metrics = _init_metrics("ExpeL-Collect")
    _safe_jsonl_clear(TRAIN_LOG_EXPEL)

    _set_graph_store_dir(TRAIN_DIR_EXPEL)
    # clear build files
    for p in [
        graph_store.CASES_PATH,
        graph_store.EDGES_FIXED_BY_PATH,
        graph_store.EDGES_SIMILAR_TO_PATH,
        graph_store.TASK_NODES_PATH,
        graph_store.EDGES_TASK_CONTAINS_PATH,
    ]:
        _rm_if_exists(p)

    MAX_TRIES = int(getattr(config, "MAX_TRIES", 2))
    ALLOW_RETRY = bool(getattr(config, "ALLOW_RETRY", True))

    traj_by_task: Dict[str, Dict[str, Any]] = {}
    persisted_cases: List[Dict[str, Any]] = []

    _pairs = [(epoch, tid) for epoch in range(int(train_epochs)) for tid in train_ids]
    for epoch, task_id in tqdm(_pairs, desc="Train Collect (ExpeL)"):
        problem = problems[task_id]
        prompt_text = problem["prompt"]

        passed_any = False
        passed_first = False
        attempts_used = 0

        total_time_ms = 0
        total_gen_ms = 0.0
        total_extra_ms = 0.0

        reflection_text = ""

        task_records = {
            "epoch": int(epoch),
            "task_id": task_id,
            "prompt": prompt_text,
            "attempts": [],
            "reflection": "",
            "success_after_reflection": False,
        }

        for attempt in range(1, MAX_TRIES + 1):
            if attempt > 1 and (not ALLOW_RETRY):
                break
            attempts_used += 1

            memory_hint = ""
            if attempt == 2 and reflection_text.strip():
                memory_hint = format_reflection_as_hint(reflection_text)

            t0 = time.perf_counter()
            messages = build_messages(prompt_text, memory_hint)
            code, usage, _raw = chat_completion(messages)
            t1 = time.perf_counter()
            gen_ms = (t1 - t0) * 1000.0
            total_gen_ms += gen_ms

            metrics["llm_calls_gen"] += 1
            in_tok = int(usage.get("input_tokens", 0) or 0)
            out_tok = int(usage.get("output_tokens", 0) or 0)
            metrics["sum_input_tokens"] += in_tok
            metrics["sum_output_tokens"] += out_tok
            metrics["sum_total_input_tokens"] += in_tok
            metrics["sum_total_output_tokens"] += out_tok

            fb = run_problem(problem, code)
            total_time_ms += int(fb.get("time_ms", 0) or 0)

            # persist attempt as a case (for later "successful cases" retrieval)
            trial = {
                "created_at": int(time.time()),
                "dataset": DATASET,
                "prompt": prompt_text,
                "task_id": task_id,
                "attempt_id": attempt,
                "code": code,
                "feedback": {
                    "passed": bool(fb.get("passed", False)),
                    "trace": fb.get("trace", "") or "",
                    "failure_type": fb.get("failure_type", "unknown"),
                },
            }
            c = make_case(trial)
            c["prompt"] = prompt_text
            c["task_id"] = task_id
            c["dataset"] = DATASET
            graph_store.save_case(c)
            persisted_cases.append(c)

            task_records["attempts"].append({
                "attempt_id": attempt,
                "memory_hint": memory_hint,
                "code": code,
                "feedback": fb,
                "usage": usage,
                "gen_ms": gen_ms,
                "case_id": c.get("case_id"),
            })

            append_jsonl(TRAIN_LOG_EXPEL, {
                "created_at": now_ts(),
                "run_id": RUN_ID,
                "dataset": DATASET,
                "phase": "train_collect",
                "method": "expel",
                "task_id": task_id,
                "epoch": int(epoch),
                "attempt_id": attempt,
                "memory_hint": memory_hint,
                "case_id": c.get("case_id"),
                "code": code,
                "feedback": fb,
                "usage": usage,
                "gen_ms": gen_ms,
            })

            if fb.get("passed", False):
                passed_any = True
                if attempt == 1:
                    passed_first = True
                else:
                    metrics["retry_success_tasks"] += 1
                    task_records["success_after_reflection"] = True
                break

            # reflection once after attempt1 failure
            if attempt == 1 and attempt < MAX_TRIES:
                rt0 = time.perf_counter()
                refl_msgs = build_reflection_messages(prompt_text, code, fb)
                refl_text, refl_usage, _refl_raw = chat_completion(refl_msgs)
                rt1 = time.perf_counter()

                reflection_text = (refl_text or "").strip()
                task_records["reflection"] = reflection_text

                r_ms = (rt1 - rt0) * 1000.0
                total_extra_ms += r_ms

                metrics["llm_calls_extra"] += 1
                rin = int(refl_usage.get("input_tokens", 0) or 0)
                rout = int(refl_usage.get("output_tokens", 0) or 0)
                metrics["sum_extra_input_tokens"] += rin
                metrics["sum_extra_output_tokens"] += rout
                metrics["sum_total_input_tokens"] += rin
                metrics["sum_total_output_tokens"] += rout

                append_jsonl(TRAIN_LOG_EXPEL, {
                    "created_at": now_ts(),
                    "run_id": RUN_ID,
                    "dataset": DATASET,
                    "phase": "train_collect",
                    "method": "expel",
                    "task_id": task_id,
                    "epoch": int(epoch),
                    "event": "reflection",
                    "reflection": reflection_text,
                    "usage": refl_usage,
                    "reflection_ms": r_ms,
                })

        if attempts_used >= 2:
            metrics["retry_used_tasks"] += 1

        metrics["n"] += 1
        metrics["pass_at_1"] += int(passed_first)
        metrics["pass_at_2"] += int(passed_any)
        metrics["avg_attempts"] += float(attempts_used)
        metrics["avg_time_ms"] += float(total_time_ms)
        metrics["avg_gen_ms"] += float(total_gen_ms)
        metrics["avg_extra_llm_ms"] += float(total_extra_ms)

        traj_by_task[f"{task_id}::e{int(epoch)}"] = task_records

    return _finalize(metrics), traj_by_task, persisted_cases


# ============================================================
# Ours: online train collection (Graph memory + Reflexion)
# Build edges online: case, contains, similar_to, fixed_by.
# ============================================================
class OnlineOursStateTrain:
    """
    Online build and retrieval:
      - add case nodes incrementally (also to FAISS)
      - add contains edges per task
      - add similar_to edges incrementally (offline-consistent scoring)
      - add fixed_by edges inside task when warning->golden happens, store diff
      - retrieve hint using existing retriever+sorting logic (same as online_eval)
    """

    def __init__(self, run_dir_build: str, clear_existing: bool = True):
        self.run_dir_build = run_dir_build
        _set_graph_store_dir(run_dir_build)

        # clear build files
        if clear_existing:
            for p in [
                graph_store.CASES_PATH,
                graph_store.EDGES_FIXED_BY_PATH,
                graph_store.EDGES_SIMILAR_TO_PATH,
                graph_store.TASK_NODES_PATH,
                graph_store.EDGES_TASK_CONTAINS_PATH,
            ]:
                _rm_if_exists(p)

        self.case_by_id: Dict[str, Dict[str, Any]] = {}
        self.fixed_by_map: Dict[str, Dict[str, Any]] = {}  # src warning case_id -> edge
        self.similar_adj: Dict[str, List[Tuple[str, float]]] = {}  # src -> [(dst, score)]
        self.task_to_case_ids: Dict[str, List[str]] = {}  # task_id -> [case_id...] newest first

        self.faiss = FaissIndex()

        # Similar_to params MUST match offline builder
        self.TOPK_SIM = int(os.getenv("TOPK_SIM", "10"))
        self.SIM_ALPHA = float(os.getenv("SIM_ALPHA", "0.8"))
        self.SIM_EPS = float(os.getenv("SIM_EPS", "1e-6"))

        self.sim_model = load_embedding_model()

        # embedding caches for incremental scoring
        self._case_ids: List[str] = []
        self._cid2idx: Dict[str, int] = {}
        self._ep: Optional[np.ndarray] = None
        self._ef: Optional[np.ndarray] = None
        self._has_fail: Optional[np.ndarray] = None

        # stats
        self.n_cases = 0
        self.n_sim_edges = 0
        self.n_fixed_edges = 0
        self.n_contains_edges = 0

    def _embed_one(self, text: str) -> np.ndarray:
        v = self.sim_model.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)[0]

    def _get_prompt_text(self, case: Dict[str, Any]) -> str:
        return (case.get("prompt") or "").strip()

    def _get_failure_text(self, case: Dict[str, Any]) -> str:
        fs = (case.get("failure_signature") or "").strip()
        return fs if fs else " "

    def _has_failure(self, case: Dict[str, Any]) -> float:
        return 1.0 if (case.get("failure_signature") or "").strip() else 0.0

    def _score_pair(self, i: int, ep_new: np.ndarray, ef_new: np.ndarray, has_fail_new: float) -> float:
        assert self._ep is not None and self._ef is not None and self._has_fail is not None
        sp = float(self._ep[i].dot(ep_new))
        sf = float(self._ef[i].dot(ef_new))
        sf = sf * float(self._has_fail[i] * has_fail_new)
        return float(self.SIM_ALPHA * sp + (1.0 - self.SIM_ALPHA) * sf)

    def _maybe_insert_topk(self, src_id: str, dst_id: str, score: float) -> None:
        if not src_id or not dst_id or src_id == dst_id:
            return
        if score >= 1.0 - self.SIM_EPS:
            return

        lst = self.similar_adj.setdefault(src_id, [])

        for i, (d, s) in enumerate(lst):
            if d == dst_id:
                if score > s:
                    lst[i] = (dst_id, float(score))
                    lst.sort(key=lambda x: x[1], reverse=True)
                    graph_store.save_similar_to({
                        "src_case_id": src_id,
                        "dst_case_id": dst_id,
                        "type": "similar_to",
                        "score": float(score),
                    })
                return

        if len(lst) < self.TOPK_SIM:
            lst.append((dst_id, float(score)))
            lst.sort(key=lambda x: x[1], reverse=True)
            self.n_sim_edges += 1
            graph_store.save_similar_to({
                "src_case_id": src_id,
                "dst_case_id": dst_id,
                "type": "similar_to",
                "score": float(score),
            })
            return

        if score > lst[-1][1]:
            lst[-1] = (dst_id, float(score))
            lst.sort(key=lambda x: x[1], reverse=True)
            self.n_sim_edges += 1
            graph_store.save_similar_to({
                "src_case_id": src_id,
                "dst_case_id": dst_id,
                "type": "similar_to",
                "score": float(score),
            })

    def add_case_online(self, case: Dict[str, Any]) -> None:
        cid = case["case_id"]
        if cid in self.case_by_id:
            return

        self.case_by_id[cid] = case
        self.n_cases += 1
        graph_store.save_case(case)

        self.faiss.add_cases([case], text_fn=_case_text_from_case)

        ptxt = self._get_prompt_text(case)
        ftxt = self._get_failure_text(case)
        has_fail_new = float(self._has_failure(case))

        ep_new = self._embed_one(ptxt)
        ef_new = self._embed_one(ftxt)

        if self._ep is None:
            self._case_ids = [cid]
            self._cid2idx = {cid: 0}
            self._ep = ep_new.reshape(1, -1)
            self._ef = ef_new.reshape(1, -1)
            self._has_fail = np.asarray([has_fail_new], dtype=np.float32)
            return

        N = len(self._case_ids)

        scores_new_to_old = np.empty((N,), dtype=np.float32)
        for i in range(N):
            scores_new_to_old[i] = self._score_pair(i, ep_new, ef_new, has_fail_new)

        k = min(self.TOPK_SIM, N)
        if k > 0:
            idx = np.argpartition(-scores_new_to_old, k - 1)[:k]
            idx = idx[np.argsort(-scores_new_to_old[idx])]
            for i in idx:
                dst_id = self._case_ids[i]
                s = float(scores_new_to_old[i])
                self._maybe_insert_topk(cid, dst_id, s)

        for i in range(N):
            src_id = self._case_ids[i]
            s = float(scores_new_to_old[i])
            self._maybe_insert_topk(src_id, cid, s)

        self._cid2idx[cid] = N
        self._case_ids.append(cid)
        self._ep = np.vstack([self._ep, ep_new.reshape(1, -1)])
        self._ef = np.vstack([self._ef, ef_new.reshape(1, -1)])
        self._has_fail = np.concatenate([self._has_fail, np.asarray([has_fail_new], dtype=np.float32)], axis=0)

    def add_contains(self, task_id: str, case_id: str, created_at: int) -> None:
        lst = self.task_to_case_ids.setdefault(task_id, [])
        if case_id in lst:
            lst.remove(case_id)
        lst.insert(0, case_id)

        self.n_contains_edges += 1
        graph_store.save_task_node({"task_id": task_id, "type": "task"})
        graph_store.save_task_contains({
            "task_id": task_id,
            "dst_case_id": case_id,
            "type": "contains",
            "created_at": int(created_at),
        })

    def add_fixed_by_if_any(self, task_id: str) -> None:
        ids = self.task_to_case_ids.get(task_id, [])
        if not ids:
            return
        cases = [self.case_by_id.get(cid) for cid in ids if cid in self.case_by_id]
        warnings = [c for c in cases if c and c.get("zone") == "warning"]
        goldens = [c for c in cases if c and c.get("zone") == "golden"]
        if not warnings or not goldens:
            return

        golden = goldens[0]  # most recent golden
        for w in warnings:
            src_id = w["case_id"]
            dst_id = golden["case_id"]
            from case_builder import hotpotqa_diff, musique_diff

            w_ds = (w.get("dataset") or "").strip().lower()
            g_ds = (golden.get("dataset") or "").strip().lower()
            is_hotpotqa = (w_ds == "hotpotqa") or (g_ds == "hotpotqa") or (DATASET == "hotpotqa")
            is_musique = (w_ds == "musique") or (g_ds == "musique") or (DATASET == "musique")

            if is_hotpotqa:
                diff = hotpotqa_diff(w.get("code", "") or "", golden.get("code", "") or "", max_lines=60)
            elif is_musique:
                diff = musique_diff(w.get("code", "") or "", golden.get("code", "") or "", max_lines=60)
            else:
                diff = unified_diff(w.get("code", "") or "", golden.get("code", "") or "", max_lines=200)
            edge = {
                "src_case_id": src_id,
                "dst_case_id": dst_id,
                "type": "fixed_by",
                "task_id": task_id,
                "diff": diff,
            }
            self.fixed_by_map[src_id] = edge
            self.n_fixed_edges += 1
            graph_store.save_fixed_by(edge)

    def update_after_attempt(self, task_id: str, prompt_text: str, attempt: int, code: str, fb: Dict[str, Any]) -> Dict[str, Any]:
        trial = {
            "created_at": int(time.time()),
            "dataset": DATASET,
            "prompt": prompt_text,
            "task_id": task_id,
            "attempt_id": attempt,
            "code": code,
            "feedback": {
                "passed": bool(fb.get("passed", False)),
                "trace": fb.get("trace", "") or "",
                "failure_type": fb.get("failure_type", "unknown"),
            },
        }
        c = make_case(trial)
        c["prompt"] = prompt_text
        c["task_id"] = task_id
        if (trial.get("dataset") or "").strip():
            c["dataset"] = (trial.get("dataset") or "").strip().lower()

        self.add_case_online(c)
        self.add_contains(task_id=task_id, case_id=c["case_id"], created_at=int(time.time()))
        self.add_fixed_by_if_any(task_id)

        return {"case_id": c.get("case_id"), "zone": c.get("zone")}

    # ---- retrieval helpers (match experiment_online.py semantics) ----
    def _dedup_case_list(self, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for c in cases:
            cid = c.get("case_id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(c)
        return out

    def _select_anchor_case_ids(self, task_id: str, max_items: int) -> List[str]:
        ids = self.task_to_case_ids.get(task_id, [])
        if not ids or max_items <= 0:
            return []
        warning_ids, other_ids = [], []
        for cid in ids:
            c = self.case_by_id.get(cid)
            if not c:
                continue
            if c.get("zone") == "warning":
                warning_ids.append(cid)
            else:
                other_ids.append(cid)
        return (warning_ids + other_ids)[:max_items]

    def _bridge_seeds_from_similar_to_with_scores(
        self,
        anchor_case_ids: List[str],
        seed_score: Dict[str, float],
        sim_bridge_k: int,
    ) -> List[str]:
        out: List[str] = []
        for ac_id in anchor_case_ids:
            for dst_id, edge_s in self.similar_adj.get(ac_id, [])[:sim_bridge_k]:
                if dst_id not in self.case_by_id:
                    continue
                prev = seed_score.get(dst_id)
                if prev is None or float(edge_s) > prev:
                    seed_score[dst_id] = float(edge_s)
                out.append(dst_id)

        seen, uniq = set(), []
        for cid in out:
            if cid in seen:
                continue
            seen.add(cid)
            uniq.append(cid)
        return uniq

    def _compute_source_scores(
        self,
        seed_ids_q_with_scores: List[Tuple[str, float]],
        seed_ids_task: List[str],
        sim_hop1_k: int,
    ) -> Dict[str, float]:
        seed_score: Dict[str, float] = {}
        for cid, s in seed_ids_q_with_scores:
            prev = seed_score.get(cid)
            if prev is None or float(s) > prev:
                seed_score[cid] = float(s)

        all_seeds: List[str] = []
        seen = set()
        for cid, _ in seed_ids_q_with_scores:
            if cid not in seen:
                seen.add(cid)
                all_seeds.append(cid)
        for cid in seed_ids_task:
            if cid not in seen:
                seen.add(cid)
                all_seeds.append(cid)

        score_map = dict(seed_score)
        for src in all_seeds:
            src_s = seed_score.get(src, score_map.get(src, 0.0))
            for dst, edge_s in self.similar_adj.get(src, [])[:sim_hop1_k]:
                cand = float(src_s) + float(edge_s)
                prev = score_map.get(dst)
                if prev is None or cand > prev:
                    score_map[dst] = cand
        return score_map

    def _sort_cases_by_score(self, cases: List[Dict[str, Any]], score_map: Dict[str, float]) -> List[Dict[str, Any]]:
        return sorted(cases, key=lambda c: float(score_map.get(c.get("case_id", ""), 0.0)), reverse=True)

    def _merge_fixsrc_then_fill(
        self,
        source_ranked: List[Dict[str, Any]],
        fix_dst_cases: List[Dict[str, Any]],
        max_items: int,
        max_fix_src: int = 1,
        include_fix_dst: bool = False,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()

        def add_case(c: Dict[str, Any]):
            cid = c.get("case_id")
            if not cid or cid in seen:
                return
            seen.add(cid)
            out.append(c)

        fix_src: List[Dict[str, Any]] = []
        for c in source_ranked:
            cid = c.get("case_id")
            if c.get("zone") == "warning" and cid in self.fixed_by_map:
                fix_src.append(c)
                if len(fix_src) >= max_fix_src:
                    break

        for c in fix_src:
            add_case(c)
            if len(out) >= max_items:
                return out

        if include_fix_dst:
            for c in fix_src:
                e = self.fixed_by_map.get(c.get("case_id"))
                if not e:
                    continue
                dst_id = e.get("dst_case_id")
                if not dst_id:
                    continue
                dst_case = self.case_by_id.get(dst_id)
                if dst_case:
                    add_case(dst_case)
                if len(out) >= max_items:
                    return out

        for c in fix_dst_cases:
            add_case(c)
            if len(out) >= max_items:
                return out

        for c in source_ranked:
            add_case(c)
            if len(out) >= max_items:
                break

        return out

    def retrieve_graph_hint(self, task_id: str, prompt_text: str) -> Tuple[str, float, Dict[str, Any]]:
        """
        Strictly follow existing retrieval + sorting (same knobs as config).
        Returns: (hint_text, retrieval_ms, debug)
        """
        t0 = time.perf_counter()

        HINT_MAX_ITEMS = int(getattr(config, "HINT_MAX_ITEMS", 5))
        FIX_MAX_DIFF_LINES = int(getattr(config, "FIX_MAX_DIFF_LINES", 80))
        MAX_FIX_SRC = int(getattr(config, "MAX_FIX_SRC", 1))
        INCLUDE_FIX_DST = bool(getattr(config, "INCLUDE_FIX_DST", False))

        ANCHOR_MAX_CASES = int(getattr(config, "ANCHOR_MAX_CASES", 1))
        SIM_BRIDGE_K = int(getattr(config, "SIM_BRIDGE_K", 5))

        if len(self.faiss.case_ids) == 0 or len(self.case_by_id) == 0:
            t1 = time.perf_counter()
            return "", (t1 - t0) * 1000.0, {"n_hint_cases": 0, "hint_case_ids": []}

        nn = self.faiss.search(prompt_text, k=int(getattr(config, "TOPK", 10)))
        seed_ids_q_with_scores = [(cid, float(s)) for cid, s in nn if cid in self.case_by_id]
        seed_ids_q = [cid for cid, _ in seed_ids_q_with_scores]

        anchor_case_ids = self._select_anchor_case_ids(task_id, ANCHOR_MAX_CASES)

        seed_score: Dict[str, float] = {}
        for cid, s in seed_ids_q_with_scores:
            prev = seed_score.get(cid)
            if prev is None or s > prev:
                seed_score[cid] = s

        seed_ids_task = self._bridge_seeds_from_similar_to_with_scores(
            anchor_case_ids=anchor_case_ids,
            seed_score=seed_score,
            sim_bridge_k=SIM_BRIDGE_K,
        )

        C_task, C_sim, C_fix, C_final = build_candidates_with_anchor(
            task_id=task_id,
            seed_case_ids_q=seed_ids_q,
            seed_case_ids_task=seed_ids_task,
            case_by_id=self.case_by_id,
            fixed_by=self.fixed_by_map,
            similar_adj=self.similar_adj,
            task_to_case_ids=self.task_to_case_ids,
            anchor_max_cases=ANCHOR_MAX_CASES,
            sim_hop1_k=int(getattr(config, "SIM_HOP1_K", 5)),
            sim_max_total=int(getattr(config, "SIM_MAX_TOTAL", 30)),
            fix_max_total=int(getattr(config, "FIX_MAX_TOTAL", 30)),
            cap_total=int(getattr(config, "CANDIDATE_CAP_TOTAL", 60)),
        )

        score_map = self._compute_source_scores(
            seed_ids_q_with_scores=seed_ids_q_with_scores,
            seed_ids_task=seed_ids_task,
            sim_hop1_k=int(getattr(config, "SIM_HOP1_K", 5)),
        )
        for cid, s in seed_score.items():
            prev = score_map.get(cid)
            if prev is None or s > float(prev):
                score_map[cid] = float(s)

        source_cases = self._dedup_case_list(C_task + C_sim)
        source_cases = self._sort_cases_by_score(source_cases, score_map)

        fix_dst_cases = self._dedup_case_list(C_fix)
        shown_cases = self._merge_fixsrc_then_fill(
            source_ranked=source_cases,
            fix_dst_cases=fix_dst_cases,
            max_items=HINT_MAX_ITEMS,
            max_fix_src=MAX_FIX_SRC,
            include_fix_dst=INCLUDE_FIX_DST,
        )

        memory_hint = make_fixed_by_hint(
            shown_cases,
            fixed_by=self.fixed_by_map,
            max_items=HINT_MAX_ITEMS,
            max_diff_lines=FIX_MAX_DIFF_LINES,
        )

        t1 = time.perf_counter()
        debug = {
            "n_C_task": len(C_task),
            "n_C_sim": len(C_sim),
            "n_C_fix": len(C_fix),
            "n_C_final": len(C_final),
            "hint_case_ids": [c.get("case_id") for c in shown_cases if c.get("case_id")],
            "anchor_case_ids": anchor_case_ids,
        }
        return memory_hint, (t1 - t0) * 1000.0, debug


def collect_train_ours(
    problems: Dict[str, Any],
    train_ids: List[str],
    train_epochs: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, Any], OnlineOursStateTrain]:
    """
    Ours train:
      - attempt1: inject graph memory hint (retrieval+ranking exactly as code)
      - if fail: reflection once, attempt2 inject (graph hint + reflection)
      - online graph build: case + contains + similar_to + fixed_by (diff)
    """
    metrics = _init_metrics("Ours-Collect")
    _safe_jsonl_clear(TRAIN_LOG_OURS)

    MAX_TRIES = int(getattr(config, "MAX_TRIES", 2))
    ALLOW_RETRY = bool(getattr(config, "ALLOW_RETRY", True))

    state = OnlineOursStateTrain(TRAIN_DIR_OURS, clear_existing=True)
    traj_by_task: Dict[str, Dict[str, Any]] = {}

    _pairs = [(epoch, tid) for epoch in range(int(train_epochs)) for tid in train_ids]
    for epoch, task_id in tqdm(_pairs, desc="Train Collect (Ours)"):
        problem = problems[task_id]
        prompt_text = problem["prompt"]

        passed_any = False
        passed_first = False
        attempts_used = 0

        total_time_ms = 0
        total_gen_ms = 0.0
        total_retrieval_ms = 0.0
        total_extra_ms = 0.0

        reflection_text = ""
        graph_hint_attempt1 = ""
        graph_hint_attempt2 = ""

        attempt1_case_id = None
        attempt2_case_id = None
        fixed_patch = ""

        task_records = {
            "epoch": int(epoch),
            "task_id": task_id,
            "prompt": prompt_text,
            "attempts": [],
            "reflection": "",
            "success_after_reflection": False,
            "attempt1_case_id": None,
            "attempt2_case_id": None,
            "fixed_patch": "",
        }

        for attempt in range(1, MAX_TRIES + 1):
            if attempt > 1 and (not ALLOW_RETRY):
                break
            attempts_used += 1

            # graph hint for this attempt (follows the strict retrieval)
            g_hint, retrieval_ms, g_debug = state.retrieve_graph_hint(task_id, prompt_text)
            total_retrieval_ms += retrieval_ms

            if attempt == 1:
                graph_hint_attempt1 = g_hint
            else:
                graph_hint_attempt2 = g_hint

            memory_hint = g_hint
            if attempt == 2 and reflection_text.strip():
                r_hint = format_reflection_as_hint(reflection_text)
                if memory_hint.strip() and r_hint.strip():
                    memory_hint = memory_hint.strip() + "\n\n" + r_hint.strip()
                else:
                    memory_hint = (memory_hint or "").strip() + (("\n\n" + r_hint.strip()) if r_hint.strip() else "")

            # generation
            t0 = time.perf_counter()
            messages = build_messages(prompt_text, memory_hint)
            code, usage, _raw = chat_completion(messages)
            t1 = time.perf_counter()
            gen_ms = (t1 - t0) * 1000.0
            total_gen_ms += gen_ms

            metrics["llm_calls_gen"] += 1
            in_tok = int(usage.get("input_tokens", 0) or 0)
            out_tok = int(usage.get("output_tokens", 0) or 0)
            metrics["sum_input_tokens"] += in_tok
            metrics["sum_output_tokens"] += out_tok
            metrics["sum_total_input_tokens"] += in_tok
            metrics["sum_total_output_tokens"] += out_tok

            fb = run_problem(problem, code)
            total_time_ms += int(fb.get("time_ms", 0) or 0)

            # update graph AFTER attempt
            upd = state.update_after_attempt(task_id, prompt_text, attempt, code, fb)
            case_id = upd.get("case_id")

            if attempt == 1:
                attempt1_case_id = case_id
                task_records["attempt1_case_id"] = case_id
            elif attempt == 2:
                attempt2_case_id = case_id
                task_records["attempt2_case_id"] = case_id

            task_records["attempts"].append({
                "attempt_id": attempt,
                "memory_hint": memory_hint,
                "graph_hint": g_hint,
                "graph_debug": g_debug,
                "code": code,
                "feedback": fb,
                "usage": usage,
                "gen_ms": gen_ms,
                "retrieval_ms": retrieval_ms,
                "case_id": case_id,
            })

            append_jsonl(TRAIN_LOG_OURS, {
                "created_at": now_ts(),
                "run_id": RUN_ID,
                "dataset": DATASET,
                "phase": "train_collect",
                "method": "ours",
                "task_id": task_id,
                "epoch": int(epoch),
                "attempt_id": attempt,
                "retrieval_ms": retrieval_ms,
                "graph_debug": g_debug,
                "memory_hint": memory_hint,
                "case_id": case_id,
                "code": code,
                "feedback": fb,
                "usage": usage,
                "gen_ms": gen_ms,
            })

            if fb.get("passed", False):
                passed_any = True
                if attempt == 1:
                    passed_first = True
                else:
                    metrics["retry_success_tasks"] += 1
                    task_records["success_after_reflection"] = True

                    # capture fixed patch if we have warning->golden edge for attempt1 case
                    if attempt1_case_id and attempt1_case_id in state.fixed_by_map:
                        fixed_patch = state.fixed_by_map[attempt1_case_id].get("diff", "") or ""
                        task_records["fixed_patch"] = fixed_patch

                break

            # reflection once after attempt1 failure
            if attempt == 1 and attempt < MAX_TRIES:
                rt0 = time.perf_counter()
                refl_msgs = build_reflection_messages(prompt_text, code, fb)
                refl_text, refl_usage, _refl_raw = chat_completion(refl_msgs)
                rt1 = time.perf_counter()

                reflection_text = (refl_text or "").strip()
                task_records["reflection"] = reflection_text

                r_ms = (rt1 - rt0) * 1000.0
                total_extra_ms += r_ms

                metrics["llm_calls_extra"] += 1
                rin = int(refl_usage.get("input_tokens", 0) or 0)
                rout = int(refl_usage.get("output_tokens", 0) or 0)
                metrics["sum_extra_input_tokens"] += rin
                metrics["sum_extra_output_tokens"] += rout
                metrics["sum_total_input_tokens"] += rin
                metrics["sum_total_output_tokens"] += rout

                append_jsonl(TRAIN_LOG_OURS, {
                    "created_at": now_ts(),
                    "run_id": RUN_ID,
                    "dataset": DATASET,
                    "phase": "train_collect",
                    "method": "ours",
                    "task_id": task_id,
                    "epoch": int(epoch),
                    "event": "reflection",
                    "reflection": reflection_text,
                    "usage": refl_usage,
                    "reflection_ms": r_ms,
                    "attempt1_case_id": attempt1_case_id,
                })

        if attempts_used >= 2:
            metrics["retry_used_tasks"] += 1

        metrics["n"] += 1
        metrics["pass_at_1"] += int(passed_first)
        metrics["pass_at_2"] += int(passed_any)
        metrics["avg_attempts"] += float(attempts_used)
        metrics["avg_time_ms"] += float(total_time_ms)
        metrics["avg_gen_ms"] += float(total_gen_ms)
        metrics["avg_retrieval_ms"] += float(total_retrieval_ms)
        metrics["avg_extra_llm_ms"] += float(total_extra_ms)

        traj_by_task[f"{task_id}::e{int(epoch)}"] = task_records

    return _finalize(metrics), traj_by_task, state


# ============================================================
# Insight extraction (ExpeL / Ours)
# ============================================================
def _extract_one_insight_llm(
    system_prompt: str,
    user_prompt: str,
) -> Tuple[str, float, Dict[str, Any]]:
    t0 = time.perf_counter()
    text, usage, _raw = chat_completion(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    )
    t1 = time.perf_counter()
    return (text or "").strip(), float((t1 - t0) * 1000.0), usage

def _dedup_insights(insights: List[str], embed_model: SentenceTransformer, thr: float = 0.90) -> List[str]:
    clean = [s.strip() for s in insights if s and s.strip()]
    if not clean:
        return []
    vecs = embed_model.encode(clean, normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype=np.float32)

    kept, kept_vecs = [], []
    for i, s in enumerate(clean):
        v = vecs[i]
        ok = True
        for kv in kept_vecs:
            if float(np.dot(v, kv)) >= thr:
                ok = False
                break
        if ok:
            kept.append(s)
            kept_vecs.append(v)
    return kept

def build_expel_insights(
    train_traj: Dict[str, Dict[str, Any]],
    max_insights: int = 5,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    ExpeL offline insights:
      - for each task with reflection: ask LLM for ONE atomic insight (<=25 words, no code)
      - dedup via embedding and cap to 5
    """
    embed_model = load_embedding_model()

    cand = []
    stats = {
        "llm_calls": 0,
        "llm_ms": 0.0,
        "sum_in_tok": 0,
        "sum_out_tok": 0,
        "n_tasks_with_reflection": 0,
        "n_candidates": 0,
        "n_after_dedup": 0,
    }

    sys = "You extract ONE generalizable debugging insight from experience."
    for _tid, rec in tqdm(train_traj.items(), desc="Offline Insights (ExpeL)"):
        refl = (rec.get("reflection") or "").strip()
        if not refl:
            continue
        stats["n_tasks_with_reflection"] += 1

        user = (
            "Given a programming task prompt and a reflection about a failure, "
            "write ONE short, reusable insight (<= 25 words), no code.\n\n"
            f"=== TASK PROMPT ===\n{_truncate(rec.get('prompt',''), 1200)}\n\n"
            f"=== REFLECTION ===\n{_truncate(refl, 1200)}\n\n"
            "Return only the insight sentence."
        )
        insight, ms, usage = _extract_one_insight_llm(sys, user)
        if insight:
            cand.append(insight)

        stats["llm_calls"] += 1
        stats["llm_ms"] += ms
        stats["sum_in_tok"] += int(usage.get("input_tokens", 0) or 0)
        stats["sum_out_tok"] += int(usage.get("output_tokens", 0) or 0)

    stats["n_candidates"] = len(cand)
    norm = [s.strip().rstrip(".") for s in cand if s and s.strip()]
    freq = Counter(norm)
    ordered = [s for s, _c in sorted(freq.items(), key=lambda x: x[1], reverse=True)]
    deduped = _dedup_insights(ordered, embed_model, thr=0.90)
    stats["n_after_dedup"] = len(deduped)

    return deduped[:max_insights], stats


def build_ours_insights(
    train_traj: Dict[str, Dict[str, Any]],
    run_dir_build: str,
    max_insights: int = 5,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Ours offline insights (aligned to your design):
      - use Reflexion + (optional) fixed patch from online-built fixed_by (warning->golden)
      - additionally provide a compact graph-memory summary used in retry (if present) to the insight extractor
      - ONE insight per task, then dedup & cap to 5
    """
    embed_model = load_embedding_model()

    cand = []
    stats = {
        "llm_calls": 0,
        "llm_ms": 0.0,
        "sum_in_tok": 0,
        "sum_out_tok": 0,
        "n_tasks_with_reflection": 0,
        "n_with_patch": 0,
        "n_candidates": 0,
        "n_after_dedup": 0,
    }

    sys = "You extract ONE generalizable debugging insight from (reflection + optional fix patch + memory context)."

    for _tid, rec in tqdm(train_traj.items(), desc="Offline Insights (Ours)"):
        refl = (rec.get("reflection") or "").strip()
        if not refl:
            continue
        stats["n_tasks_with_reflection"] += 1

        patch = (rec.get("fixed_patch") or "").strip()
        if patch:
            stats["n_with_patch"] += 1

        # memory context: reuse the graph hint used in retry if logged; else empty
        retry_hint = ""
        attempts = rec.get("attempts") or []
        for a in attempts:
            if int(a.get("attempt_id", 0) or 0) == 2:
                retry_hint = (a.get("graph_hint") or "").strip()
                break

        user = (
            "You will be given a task prompt, a reflection after the first failure, "
            "and optionally a fix patch (unified diff) from a successful correction and/or memory context.\n"
            "Write ONE short, reusable debugging insight (<= 25 words), no code.\n\n"
            f"=== TASK PROMPT ===\n{_truncate(rec.get('prompt',''), 1200)}\n\n"
            f"=== REFLECTION ===\n{_truncate(refl, 1200)}\n\n"
        )
        if patch:
            user += f"=== FIX PATCH (UNIFIED DIFF, TRUNCATED) ===\n{_truncate(patch, 1200)}\n\n"
        if retry_hint:
            user += f"=== MEMORY CONTEXT (TRUNCATED) ===\n{_truncate(retry_hint, 800)}\n\n"
        user += "Return only the insight sentence."

        insight, ms, usage = _extract_one_insight_llm(sys, user)
        if insight:
            cand.append(insight)

        stats["llm_calls"] += 1
        stats["llm_ms"] += ms
        stats["sum_in_tok"] += int(usage.get("input_tokens", 0) or 0)
        stats["sum_out_tok"] += int(usage.get("output_tokens", 0) or 0)

    stats["n_candidates"] = len(cand)
    norm = [s.strip().rstrip(".") for s in cand if s and s.strip()]
    freq = Counter(norm)
    ordered = [s for s, _c in sorted(freq.items(), key=lambda x: x[1], reverse=True)]
    deduped = _dedup_insights(ordered, embed_model, thr=0.90)
    stats["n_after_dedup"] = len(deduped)

    return deduped[:max_insights], stats


# ============================================================
# Test runners (offline-eval)
# ============================================================
def _format_expel_case_hint(golden_cases: List[Dict[str, Any]]) -> str:
    items = []
    for c in (golden_cases or [])[:5]:
        items.append(f"- golden: task_id={c.get('task_id')}")
    if not items:
        return ""
    return "SIMILAR SUCCESS CASES:\n" + "\n".join(items)

def run_test_expel(
    problems: Dict[str, Any],
    test_ids: List[str],
    insights: List[str],
    train_cases: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    ExpeL test:
      - attempt1: inject (insights<=5 + similar-success<=5)
      - attempt2: same hint (no test-time reflection to keep cost aligned)
    """
    metrics = _init_metrics("ExpeL-Test")
    _safe_jsonl_clear(TEST_TRIALS_EXPEL)

    MAX_TRIES = int(getattr(config, "MAX_TRIES", 2))
    ALLOW_RETRY = bool(getattr(config, "ALLOW_RETRY", True))

    # FAISS over ONLY golden cases from ExpeL train
    faiss = FaissIndex()
    train_golden = [c for c in train_cases if c.get("zone") == "golden"]
    if train_golden:
        faiss.add_cases(train_golden, text_fn=_case_text_from_case)
    case_by_id = {c["case_id"]: c for c in train_golden}

    insights_block = _format_insights_block("EXPEL", insights, max_items=5)

    for task_id in tqdm(test_ids, desc="Test (ExpeL)"):
        problem = problems[task_id]
        prompt_text = problem["prompt"]

        passed_any = False
        passed_first = False
        attempts_used = 0

        total_time_ms = 0
        total_gen_ms = 0.0

        # similar top5 golden
        golden_cases = []
        if len(faiss.case_ids) > 0:
            nn = faiss.search(prompt_text, k=5)
            for cid, _s in nn:
                if cid in case_by_id:
                    golden_cases.append(case_by_id[cid])

        case_hint = _format_expel_case_hint(golden_cases)
        parts = [p for p in [insights_block, case_hint] if p.strip()]
        memory_hint = "\n\n".join(parts).strip()

        for attempt in range(1, MAX_TRIES + 1):
            if attempt > 1 and (not ALLOW_RETRY):
                break
            attempts_used += 1

            t0 = time.perf_counter()
            messages = build_messages(prompt_text, memory_hint)
            code, usage, _raw = chat_completion(messages)
            t1 = time.perf_counter()
            gen_ms = (t1 - t0) * 1000.0
            total_gen_ms += gen_ms

            metrics["llm_calls_gen"] += 1
            in_tok = int(usage.get("input_tokens", 0) or 0)
            out_tok = int(usage.get("output_tokens", 0) or 0)
            metrics["sum_input_tokens"] += in_tok
            metrics["sum_output_tokens"] += out_tok
            metrics["sum_total_input_tokens"] += in_tok
            metrics["sum_total_output_tokens"] += out_tok

            fb = run_problem(problem, code)
            total_time_ms += int(fb.get("time_ms", 0) or 0)

            append_jsonl(TEST_TRIALS_EXPEL, {
                "created_at": now_ts(),
                "run_id": RUN_ID,
                "dataset": DATASET,
                "phase": "test",
                "group": "ExpeL-Test",
                "task_id": task_id,
                "attempt_id": attempt,
                "memory_hint": memory_hint,
                "code": code,
                "feedback": fb,
                "usage": usage,
                "gen_ms": gen_ms,
            })

            if fb.get("passed", False):
                passed_any = True
                if attempt == 1:
                    passed_first = True
                else:
                    metrics["retry_success_tasks"] += 1
                break

        if attempts_used >= 2:
            metrics["retry_used_tasks"] += 1

        metrics["n"] += 1
        metrics["pass_at_1"] += int(passed_first)
        metrics["pass_at_2"] += int(passed_any)
        metrics["avg_attempts"] += float(attempts_used)
        metrics["avg_time_ms"] += float(total_time_ms)
        metrics["avg_gen_ms"] += float(total_gen_ms)

    return _finalize(metrics)


def run_test_ours(
    problems: Dict[str, Any],
    test_ids: List[str],
    insights: List[str],
    run_dir_build: str,
) -> Dict[str, Any]:
    """
    Ours test:
      - load train graph built ONLINE (cases + contains + similar_to + fixed_by)
      - retrieve and rank cases strictly using retriever/build_candidates_with_anchor + make_fixed_by_hint
      - inject (insights<=5 + memory_hint<=5 cases) in attempt1; attempt2 uses same hint
    """
    metrics = _init_metrics("Ours-Test")
    _safe_jsonl_clear(TEST_TRIALS_OURS)

    MAX_TRIES = int(getattr(config, "MAX_TRIES", 2))
    ALLOW_RETRY = bool(getattr(config, "ALLOW_RETRY", True))

    _set_graph_store_dir(run_dir_build)
    case_by_id, fixed_by_map, similar_adj, task_to_case_ids = build_maps()

    faiss = FaissIndex()
    train_cases = graph_store.load_cases()
    if train_cases:
        faiss.add_cases(train_cases, text_fn=_case_text_from_case)

    insights_block = _format_insights_block("OURS", insights, max_items=5)

    # local helpers mirror your frozen sorting logic (same as your prior offline script)
    def _dedup_case_list(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for c in cases:
            cid = c.get("case_id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(c)
        return out

    def _select_anchor_case_ids(task_id: str, max_items: int) -> List[str]:
        ids = task_to_case_ids.get(task_id, [])
        if not ids or max_items <= 0:
            return []
        warning_ids, other_ids = [], []
        for cid in ids:
            c = case_by_id.get(cid)
            if not c:
                continue
            if c.get("zone") == "warning":
                warning_ids.append(cid)
            else:
                other_ids.append(cid)
        return (warning_ids + other_ids)[:max_items]

    def _bridge_seeds(anchor_case_ids: List[str], sim_bridge_k: int) -> List[str]:
        out = []
        for ac_id in anchor_case_ids:
            for dst_id, _s in similar_adj.get(ac_id, [])[:sim_bridge_k]:
                if dst_id in case_by_id:
                    out.append(dst_id)
        seen = set()
        uniq = []
        for x in out:
            if x in seen:
                continue
            seen.add(x)
            uniq.append(x)
        return uniq

    def _compute_source_scores(seed_ids_q_with_scores: List[Tuple[str, float]], seed_ids_task: List[str], sim_hop1_k: int) -> Dict[str, float]:
        seed_score = {}
        for cid, s in seed_ids_q_with_scores:
            seed_score[cid] = max(seed_score.get(cid, -1e9), float(s))
        all_seeds = []
        seen = set()
        for cid, _ in seed_ids_q_with_scores:
            if cid not in seen:
                seen.add(cid)
                all_seeds.append(cid)
        for cid in seed_ids_task:
            if cid not in seen:
                seen.add(cid)
                all_seeds.append(cid)

        score_map = dict(seed_score)
        for src in all_seeds:
            src_s = seed_score.get(src, score_map.get(src, 0.0))
            for dst, edge_s in similar_adj.get(src, [])[:sim_hop1_k]:
                cand = float(src_s) + float(edge_s)
                if cand > score_map.get(dst, -1e9):
                    score_map[dst] = cand
        return score_map

    def _sort_cases_by_score(cases: List[Dict[str, Any]], score_map: Dict[str, float]) -> List[Dict[str, Any]]:
        return sorted(cases, key=lambda c: float(score_map.get(c.get("case_id", ""), 0.0)), reverse=True)

    def _merge_fixsrc_then_fill(source_ranked: List[Dict[str, Any]], fix_dst_cases: List[Dict[str, Any]], max_items: int) -> List[Dict[str, Any]]:
        out = []
        seen = set()

        def add(c):
            cid = c.get("case_id")
            if not cid or cid in seen:
                return
            seen.add(cid)
            out.append(c)

        for c in source_ranked:
            cid = c.get("case_id")
            if c.get("zone") == "warning" and cid in fixed_by_map:
                add(c)
                break

        for c in fix_dst_cases:
            add(c)
            if len(out) >= max_items:
                return out

        for c in source_ranked:
            add(c)
            if len(out) >= max_items:
                break
        return out

    for task_id in tqdm(test_ids, desc="Test (Ours)"):
        problem = problems[task_id]
        prompt_text = problem["prompt"]

        passed_any = False
        passed_first = False
        attempts_used = 0

        total_time_ms = 0
        total_gen_ms = 0.0
        total_retrieval_ms = 0.0

        # build case-level memory hint (<=5) once per task
        t0 = time.perf_counter()
        HINT_MAX_ITEMS = int(getattr(config, "HINT_MAX_ITEMS", 5))
        FIX_MAX_DIFF_LINES = int(getattr(config, "FIX_MAX_DIFF_LINES", 80))
        ANCHOR_MAX_CASES = int(getattr(config, "ANCHOR_MAX_CASES", 1))
        SIM_BRIDGE_K = int(getattr(config, "SIM_BRIDGE_K", 5))

        case_hint = ""
        debug = {}

        if len(faiss.case_ids) > 0:
            nn = faiss.search(prompt_text, k=int(getattr(config, "TOPK", 10)))
            seed_ids_q_with_scores = [(cid, float(s)) for cid, s in nn if cid in case_by_id]
            seed_ids_q = [cid for cid, _ in seed_ids_q_with_scores]

            anchor_case_ids = _select_anchor_case_ids(task_id, ANCHOR_MAX_CASES)
            seed_ids_task = _bridge_seeds(anchor_case_ids, SIM_BRIDGE_K)

            C_task, C_sim, C_fix, C_final = build_candidates_with_anchor(
                task_id=task_id,
                seed_case_ids_q=seed_ids_q,
                seed_case_ids_task=seed_ids_task,
                case_by_id=case_by_id,
                fixed_by=fixed_by_map,
                similar_adj=similar_adj,
                task_to_case_ids=task_to_case_ids,
                anchor_max_cases=ANCHOR_MAX_CASES,
                sim_hop1_k=int(getattr(config, "SIM_HOP1_K", 5)),
                sim_max_total=int(getattr(config, "SIM_MAX_TOTAL", 30)),
                fix_max_total=int(getattr(config, "FIX_MAX_TOTAL", 30)),
                cap_total=int(getattr(config, "CANDIDATE_CAP_TOTAL", 60)),
            )

            score_map = _compute_source_scores(seed_ids_q_with_scores, seed_ids_task, int(getattr(config, "SIM_HOP1_K", 5)))
            source_cases = _dedup_case_list(C_task + C_sim)
            source_cases = _sort_cases_by_score(source_cases, score_map)

            fix_dst_cases = _dedup_case_list(C_fix)
            shown = _merge_fixsrc_then_fill(source_cases, fix_dst_cases, HINT_MAX_ITEMS)

            case_hint = make_fixed_by_hint(
                shown,
                fixed_by=fixed_by_map,
                max_items=HINT_MAX_ITEMS,
                max_diff_lines=FIX_MAX_DIFF_LINES,
            )

            debug = {
                "n_C_task": len(C_task),
                "n_C_sim": len(C_sim),
                "n_C_fix": len(C_fix),
                "n_C_final": len(C_final),
                "hint_case_ids": [c.get("case_id") for c in shown if c.get("case_id")],
                "anchor_case_ids": anchor_case_ids,
            }

        t1 = time.perf_counter()
        retrieval_ms = (t1 - t0) * 1000.0
        total_retrieval_ms += retrieval_ms

        parts = [p for p in [insights_block, case_hint] if p.strip()]
        memory_hint = "\n\n".join(parts).strip()

        for attempt in range(1, MAX_TRIES + 1):
            if attempt > 1 and (not ALLOW_RETRY):
                break
            attempts_used += 1

            t0 = time.perf_counter()
            messages = build_messages(prompt_text, memory_hint)
            code, usage, _raw = chat_completion(messages)
            t1 = time.perf_counter()
            gen_ms = (t1 - t0) * 1000.0
            total_gen_ms += gen_ms

            metrics["llm_calls_gen"] += 1
            in_tok = int(usage.get("input_tokens", 0) or 0)
            out_tok = int(usage.get("output_tokens", 0) or 0)
            metrics["sum_input_tokens"] += in_tok
            metrics["sum_output_tokens"] += out_tok
            metrics["sum_total_input_tokens"] += in_tok
            metrics["sum_total_output_tokens"] += out_tok

            fb = run_problem(problem, code)
            total_time_ms += int(fb.get("time_ms", 0) or 0)

            append_jsonl(TEST_TRIALS_OURS, {
                "created_at": now_ts(),
                "run_id": RUN_ID,
                "dataset": DATASET,
                "phase": "test",
                "group": "Ours-Test",
                "task_id": task_id,
                "attempt_id": attempt,
                "retrieval_ms": retrieval_ms,
                "memory_hint": memory_hint,
                "ours_debug": debug,
                "code": code,
                "feedback": fb,
                "usage": usage,
                "gen_ms": gen_ms,
            })

            if fb.get("passed", False):
                passed_any = True
                if attempt == 1:
                    passed_first = True
                else:
                    metrics["retry_success_tasks"] += 1
                break

        if attempts_used >= 2:
            metrics["retry_used_tasks"] += 1

        metrics["n"] += 1
        metrics["pass_at_1"] += int(passed_first)
        metrics["pass_at_2"] += int(passed_any)
        metrics["avg_attempts"] += float(attempts_used)
        metrics["avg_time_ms"] += float(total_time_ms)
        metrics["avg_gen_ms"] += float(total_gen_ms)
        metrics["avg_retrieval_ms"] += float(total_retrieval_ms)

    return _finalize(metrics)


# ============================================================
# Main
# ============================================================

def _aggregate_across_seeds(per_seed_out: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate key metrics across seeds (mean/std), keeping split sizes constant."""
    def _mean_std(xs: List[float]) -> Tuple[float, float]:
        if not xs:
            return 0.0, 0.0
        arr = np.asarray(xs, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=0))

    def _agg_metrics(path: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = {"n_runs": len(path)}
        numeric_keys = [
            "pass_at_1", "pass_at_2",
            "avg_attempts", "avg_time_ms", "avg_retrieval_ms", "avg_gen_ms", "avg_extra_llm_ms",
            "llm_calls_gen", "llm_calls_extra",
            "sum_input_tokens", "sum_output_tokens",
            "sum_extra_input_tokens", "sum_extra_output_tokens",
            "sum_total_input_tokens", "sum_total_output_tokens",
            "retry_used_tasks", "retry_success_tasks",
        ]
        for k in numeric_keys:
            vals = [float(m.get(k, 0.0) or 0.0) for m in path]
            mu, sd = _mean_std(vals)
            out[f"{k}_mean"] = mu
            out[f"{k}_std"] = sd
        out["n_tasks"] = int(path[0].get("n", 0) or 0)
        out["dataset"] = DATASET
        return out

    train_expel = [o["train_collect"]["expel"] for o in per_seed_out]
    train_ours  = [o["train_collect"]["ours"] for o in per_seed_out]
    test_expel  = [o["test"]["expel"] for o in per_seed_out]
    test_ours   = [o["test"]["ours"] for o in per_seed_out]

    return {
        "dataset": DATASET,
        "n_seeds": len(per_seed_out),
        "seeds": [int(o.get("split_seed", 0) or 0) for o in per_seed_out],
        "train_collect": {
            "expel": _agg_metrics(train_expel),
            "ours":  _agg_metrics(train_ours),
        },
        "test": {
            "expel": _agg_metrics(test_expel),
            "ours":  _agg_metrics(test_ours),
        },
    }


def main():
    problems = load_problems()
    all_ids = list(iter_task_ids(problems))

    seeds = _parse_seeds()
    train_epochs = int(os.getenv("TRAIN_EPOCHS", "1"))
    train_ratio = float(getattr(config, "OFFLINE_TRAIN_RATIO", 0.7))
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"OFFLINE_TRAIN_RATIO must be in (0, 1), got {train_ratio}")

    per_seed_out: List[Dict[str, Any]] = []

    base_run_id = os.getenv("RUN_ID_BASE", str(int(time.time())))

    for seed in seeds:
        _set_all_seeds(seed)
        run_id = f"{DATASET}_{base_run_id}_seed{seed}"
        _set_run_paths(run_id)

        # split: default 7:3 (shuffle); override only via OFFLINE_TRAIN_RATIO.
        rng = random.Random(seed)
        ids = list(all_ids)
        rng.shuffle(ids)

        n_total = len(ids)
        n_train = int(round(n_total * train_ratio))
        if n_total > 1:
            n_train = max(1, min(n_total - 1, n_train))
        train_ids = ids[:n_train]
        test_ids = ids[n_train:]

        # debug slice (keep same as your current script behavior)
        # train_ids = train_ids[:25]
        # test_ids = test_ids[:5]

        with open(SPLIT_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "run_id": RUN_ID,
                "dataset": DATASET,
                "seed": seed,
                "n_total": n_total,
                "n_train": len(train_ids),
                "n_test": len(test_ids),
                "train_ratio": train_ratio,
                "test_ratio": 1.0 - train_ratio,
                "train_ids": train_ids,
                "test_ids": test_ids,
                "train_epochs": train_epochs,
            }, f, ensure_ascii=False, indent=2)

        # 1) train collect (multi-epoch accumulation; graph/cases persist within this seed)
        expel_collect_metrics, expel_traj, expel_cases = collect_train_expel(
            problems, train_ids, train_epochs=train_epochs
        )
        ours_collect_metrics,  ours_traj,  ours_state = collect_train_ours(
            problems, train_ids, train_epochs=train_epochs
        )

        # 2) offline insights (<=5 each) — strictly keep old behavior
        expel_insights, expel_insight_stats = build_expel_insights(expel_traj, max_insights=5)
        ours_insights,  ours_insight_stats  = build_ours_insights(
            ours_traj, run_dir_build=TRAIN_DIR_OURS, max_insights=5
        )

        # 3) test
        expel_test_metrics = run_test_expel(problems, test_ids, expel_insights, expel_cases)
        ours_test_metrics  = run_test_ours(problems, test_ids, ours_insights, run_dir_build=TRAIN_DIR_OURS)

        out = {
            "run_id": RUN_ID,
            "dataset": DATASET,
            "split_seed": seed,
            "split": {
                "n_total": n_total,
                "n_train": len(train_ids),
                "n_test": len(test_ids),
                "train_ratio": train_ratio,
                "test_ratio": 1.0 - train_ratio,
                "train_ids": train_ids,
                "test_ids": test_ids,
            },
            "train_epochs": train_epochs,
            "paths": {
                "run_dir": RUN_DIR,
                "split": SPLIT_PATH,
                "train_log_expel": TRAIN_LOG_EXPEL,
                "train_log_ours": TRAIN_LOG_OURS,
                "test_trials_expel": TEST_TRIALS_EXPEL,
                "test_trials_ours": TEST_TRIALS_OURS,
                "train_dir_expel": TRAIN_DIR_EXPEL,
                "train_dir_ours": TRAIN_DIR_OURS,
            },
            "train_collect": {
                "expel": expel_collect_metrics,
                "ours": ours_collect_metrics,
            },
            "offline_build": {
                "expel_insights": {
                    "insights": expel_insights,
                    "stats": expel_insight_stats,
                    "cap": 5,
                },
                "ours_insights": {
                    "insights": ours_insights,
                    "stats": ours_insight_stats,
                    "cap": 5,
                },
                "ours_graph_dir": TRAIN_DIR_OURS,
            },
            "test": {
                "expel": expel_test_metrics,
                "ours": ours_test_metrics,
            },
        }

        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

        per_seed_out.append(out)

        print(f"[seed {seed}] metrics -> {METRICS_PATH}")

    # aggregate across seeds
    agg = _aggregate_across_seeds(per_seed_out)
    agg_path = os.path.join(RUN_DIR, f"metrics_expel_vs_ours_agg_{DATASET}_{base_run_id}.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "dataset": DATASET,
        "run_dir": RUN_DIR,
        "run_id_base": base_run_id,
        "seeds": seeds,
        "train_epochs": train_epochs,
        "aggregate": agg_path,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
