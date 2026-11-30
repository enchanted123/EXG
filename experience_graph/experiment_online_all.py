# experiment_online_all.py (online evaluation; supports humaneval/evalplus/hotpotqa/musique/alfworld)

import os
import json
import time
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from tqdm import tqdm

import config
from config import parse_seeds_from_env
from dataset import iter_task_ids, resolve_dataset, load_problems as load_problems_for_dataset
from llm_client import chat_completion
from logger import append_jsonl, now_ts, build_run_provenance


from prompt import build_messages, _clip_text
from prompt import build_reflection_messages, format_reflection_as_hint
from prompt import (
    build_se_revision_messages,
    build_se_recombine_messages,
    build_strong_revision_messages,
    parse_revision_output,
)

from index import FaissIndex, load_embedding_model
import graph_store
from case_builder import make_case, unified_diff, case_retrieval_text as _case_text_from_case
from runner import sanitize_alfworld_feedback, run_problem_for_dataset

from retriever import (
    OnlineAMemState, OnlineReasoningBankState, OnlineFlatCaseMemoryState,
    build_candidates_with_anchor,
    make_fixed_by_hint,
)

import re

def _normalize_support_titles(titles):
    out = []
    for t in titles or []:
        s = str(t).strip()
        s = s.strip(" \t\r\n[]()<>\"'")
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append(s)
    return out

# -------------------------
# Dataset switch
# -------------------------
DATASET = resolve_dataset(os.getenv("DATASET", getattr(config, "DATASET", "humaneval")))
setattr(config, "DATASET", DATASET)

def load_problems() -> Dict[str, Any]:
    return load_problems_for_dataset(DATASET, config)


def _run_provenance() -> Dict[str, Any]:
    return build_run_provenance(
        dataset=DATASET, run_id=RUN_ID_BASE, groups=GROUPS,
        config=config, code_dir=Path(__file__).resolve().parent,
    )


def _write_run_manifest() -> str:
    path = os.path.join(RUN_DIR_EVAL, f"run_manifest_{RUN_ID_BASE}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_run_provenance(), f, ensure_ascii=False, indent=2)
    return path


def run_problem(problem: Dict[str, Any], code: str) -> Dict[str, Any]:
    return run_problem_for_dataset(DATASET, problem, code)


def _safe_feedback_for_memory(feedback: Dict[str, Any]) -> Dict[str, Any]:
    if DATASET == "alfworld":
        return sanitize_alfworld_feedback(feedback or {})
    return dict(feedback or {})


# -------------------------
# Run dir & run id (dataset-isolated by default)
# -------------------------
# If user doesn't override RUN_DIR_EVAL, we isolate by dataset:
#   runs/online_eval_humaneval
#   runs/online_eval_humaneval
RUN_DIR_EVAL = os.getenv("RUN_DIR_EVAL", f"runs/online_eval_{DATASET}")
os.makedirs(RUN_DIR_EVAL, exist_ok=True)

# Base run id (actual per-seed run_id will suffix this)
_RUN_ID_RAW = os.getenv("RUN_ID", str(now_ts()))
# Also isolate run_id names to avoid collisions if same RUN_ID used across datasets
if _RUN_ID_RAW.startswith(f"{DATASET}_"):
    RUN_ID_BASE = _RUN_ID_RAW
else:
    RUN_ID_BASE = f"{DATASET}_{_RUN_ID_RAW}"

# These paths are set per-seed run (see set_run_paths)
RUN_ID = RUN_ID_BASE
TRIALS_EVAL_PATH = ""
TASK_SUMMARY_PATH = ""
METRICS_PATH = ""
CURVE_PATH = ""
METRICS_AVG_PATH = ""
METRICS_PER_SEED_PATH = ""

def set_global_seed(seed: int) -> None:
    """Best-effort reproducibility across python/random/numpy (+ optional torch)."""
    seed = int(seed)
    setattr(config, "CURRENT_RUN_SEED", seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True  # type: ignore
        torch.backends.cudnn.benchmark = False  # type: ignore
    except (ImportError, RuntimeError, AttributeError):
        pass

def set_run_paths(run_id: str) -> None:
    """Update global output paths for a specific run_id (used for multi-seed runs)."""
    global RUN_ID, TRIALS_EVAL_PATH, TASK_SUMMARY_PATH, METRICS_PATH, CURVE_PATH, METRICS_AVG_PATH, METRICS_PER_SEED_PATH
    RUN_ID = str(run_id)
    TRIALS_EVAL_PATH = os.path.join(RUN_DIR_EVAL, f"trials_eval_online_run_{RUN_ID}.jsonl")
    TASK_SUMMARY_PATH = os.path.join(RUN_DIR_EVAL, f"task_summary_online_run_{RUN_ID}.jsonl")
    METRICS_PATH = os.path.join(RUN_DIR_EVAL, f"metrics_eval_online_run_{RUN_ID}.json")
    CURVE_PATH = os.path.join(RUN_DIR_EVAL, f"learning_curve_online_run_{RUN_ID}.jsonl")
    # aggregate outputs (written once after all seeds)
    METRICS_AVG_PATH = os.path.join(RUN_DIR_EVAL, f"metrics_eval_online_avg_run_{RUN_ID_BASE}.json")
    METRICS_PER_SEED_PATH = os.path.join(RUN_DIR_EVAL, f"metrics_eval_online_per_seed_run_{RUN_ID_BASE}.json")

# Optional: persist online-built graph for debugging/replay
# IMPORTANT: In multi-group runs, we isolate persisted graph files per-group to avoid duplicate appends.
PERSIST_GRAPH = bool(int(os.getenv("PERSIST_GRAPH", "1")))

# Base build dir for this run (each group writes to a subdir)
RUN_DIR_BUILD_BASE = os.path.join(RUN_DIR_EVAL, f"build_{RUN_ID_BASE}")
if PERSIST_GRAPH:
    os.makedirs(RUN_DIR_BUILD_BASE, exist_ok=True)

def set_build_paths_for_group(run_id: str, group_name: str) -> str:
    """Point graph_store paths to a group-specific directory.

    This prevents duplicated records when multiple groups build graphs in one run.
    Returns the group build directory path.
    """
    if not PERSIST_GRAPH:
        return ""
    safe_group = group_name.replace("/", "_").replace(" ", "_")
    base = os.path.join(RUN_DIR_EVAL, f"build_{run_id}", safe_group)
    os.makedirs(base, exist_ok=True)

    graph_store.RUN_DIR_BUILD = base
    graph_store.CASES_PATH = os.path.join(base, "cases.jsonl")
    graph_store.EDGES_FIXED_BY_PATH = os.path.join(base, "edges_fixed_by.jsonl")
    graph_store.EDGES_SIMILAR_TO_PATH = os.path.join(base, "edges_similar_to.jsonl")
    graph_store.TASK_NODES_PATH = os.path.join(base, "task_nodes.jsonl")
    graph_store.EDGES_TASK_CONTAINS_PATH = os.path.join(base, "edges_task_contains.jsonl")
    return base

# ============================================================
# Ours-Online: utilities (same semantics as frozen)
# ============================================================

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

def _select_anchor_case_ids(
    task_id: str,
    task_to_case_ids: Dict[str, List[str]],
    case_by_id: Dict[str, Any],
    max_items: int,
) -> List[str]:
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

def _bridge_seeds_from_similar_to_with_scores(
    anchor_case_ids: List[str],
    similar_adj: Dict[str, List[Tuple[str, float]]],
    case_by_id: Dict[str, Any],
    seed_score: Dict[str, float],
    sim_bridge_k: int,
) -> List[str]:
    out: List[str] = []
    for ac_id in anchor_case_ids:
        for dst_id, edge_s in similar_adj.get(ac_id, [])[:sim_bridge_k]:
            if dst_id not in case_by_id:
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
    seed_ids_q_with_scores: List[Tuple[str, float]],
    seed_ids_task: List[str],
    similar_adj: Dict[str, List[Tuple[str, float]]],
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
        for dst, edge_s in similar_adj.get(src, [])[:sim_hop1_k]:
            cand = float(src_s) + float(edge_s)
            prev = score_map.get(dst)
            if prev is None or cand > prev:
                score_map[dst] = cand
    return score_map

def _sort_cases_by_score(cases: List[Dict[str, Any]], score_map: Dict[str, float]) -> List[Dict[str, Any]]:
    return sorted(
        cases,
        key=lambda c: float(score_map.get(c.get("case_id", ""), 0.0)),
        reverse=True,
    )

def _merge_fixsrc_then_fill(
    source_ranked: List[Dict[str, Any]],
    fix_dst_cases: List[Dict[str, Any]],
    fixed_by_map: Dict[str, Any],
    case_by_id: Dict[str, Any],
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
        if c.get("zone") == "warning" and cid in fixed_by_map:
            fix_src.append(c)
            if len(fix_src) >= max_fix_src:
                break

    for c in fix_src:
        add_case(c)
        if len(out) >= max_items:
            return out

    if include_fix_dst:
        for c in fix_src:
            e = fixed_by_map.get(c.get("case_id"))
            if not e:
                continue
            dst_id = e.get("dst_case_id")
            if not dst_id:
                continue
            dst_case = case_by_id.get(dst_id)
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




def _alfworld_cases_compatible(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    a_ds = str(a.get("dataset") or "").strip().lower()
    b_ds = str(b.get("dataset") or "").strip().lower()
    if a_ds != "alfworld" and b_ds != "alfworld":
        return True
    a_type = str(a.get("task_type") or "").strip().lower()
    b_type = str(b.get("task_type") or "").strip().lower()
    return not (a_type and b_type) or a_type == b_type


def _select_alfworld_balanced_cases(
    source_ranked: List[Dict[str, Any]],
    fix_dst_cases: List[Dict[str, Any]],
    fixed_by_map: Dict[str, Dict[str, Any]],
    *,
    max_items: int,
) -> List[Dict[str, Any]]:
    """Avoid an ALFWorld hint budget filled entirely by warning cases."""
    out: List[Dict[str, Any]] = []
    seen = set()

    def add(case: Dict[str, Any]) -> None:
        cid = case.get("case_id")
        if not cid or cid in seen or len(out) >= max_items:
            return
        seen.add(cid)
        out.append(case)

    # A verified warning->repair relation is the strongest signal.
    for case in source_ranked:
        if case.get("case_id") in fixed_by_map:
            add(case)
            break

    # Successful phase patterns must remain visible even when warnings dominate.
    golden_budget = max(1, min(2, max_items // 2))
    n_golden = 0
    for case in list(source_ranked) + list(fix_dst_cases):
        if case.get("zone") == "golden":
            before = len(out)
            add(case)
            if len(out) > before:
                n_golden += 1
            if n_golden >= golden_budget:
                break

    # Fill the remaining budget with the most relevant failures/patterns.
    for case in source_ranked:
        add(case)
        if len(out) >= max_items:
            break
    return out

# ============================================================
# Ours-Online: runtime state with OFFLINE-CONSISTENT similar_to
# ============================================================
class OnlineOursState:
    """
    Online build:
      - add case nodes incrementally
      - add contains edges per task
      - add similar_to edges incrementally
      - add fixed_by edges inside a task when warning -> golden appears, store diff
    """

    def __init__(self):
        self.case_by_id: Dict[str, Dict[str, Any]] = {}
        self.fixed_by_map: Dict[str, Dict[str, Any]] = {}  # src warning case_id -> edge
        self.similar_adj: Dict[str, List[Tuple[str, float]]] = {}  # src -> [(dst, score)]
        self.task_to_case_ids: Dict[str, List[str]] = {}  # task_id -> [case_id...] newest first

        # Retrieval FAISS (prompt-based seeds)
        self.faiss = FaissIndex()

        # Similar_to scoring parameters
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
        self.n_golden_cases = 0
        self.n_warning_cases = 0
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
                return

        if len(lst) < self.TOPK_SIM:
            lst.append((dst_id, float(score)))
            lst.sort(key=lambda x: x[1], reverse=True)
            self.n_sim_edges += 1
            if PERSIST_GRAPH:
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
            if PERSIST_GRAPH:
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
        if case.get("zone") == "golden":
            self.n_golden_cases += 1
        elif case.get("zone") == "warning":
            self.n_warning_cases += 1
        if PERSIST_GRAPH:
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

        scores_new_to_old = np.full((N,), -np.inf, dtype=np.float32)
        compatible_indices: List[int] = []
        for i in range(N):
            old_case = self.case_by_id.get(self._case_ids[i], {})
            if not _alfworld_cases_compatible(case, old_case):
                continue
            compatible_indices.append(i)
            scores_new_to_old[i] = self._score_pair(i, ep_new, ef_new, has_fail_new)
        compatible_set = set(compatible_indices)

        k = min(self.TOPK_SIM, len(compatible_indices))
        if k > 0:
            compat = np.asarray(compatible_indices, dtype=np.int64)
            local_scores = scores_new_to_old[compat]
            local_idx = np.argpartition(-local_scores, k - 1)[:k]
            idx = compat[local_idx]
            idx = idx[np.argsort(-scores_new_to_old[idx])]
            for i in idx:
                dst_id = self._case_ids[i]
                s = float(scores_new_to_old[i])
                self._maybe_insert_topk(cid, dst_id, s)

        for i in range(N):
            src_id = self._case_ids[i]
            if i not in compatible_set:
                continue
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
        if PERSIST_GRAPH:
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

        # dataset-specific fixed_by diff (NO gold injected)
        from case_builder import alfworld_diff, hotpotqa_diff, musique_diff

        for w in warnings:
            src_id = w["case_id"]
            dst_id = golden["case_id"]

            w_ds = (w.get("dataset") or "").strip().lower()
            g_ds = (golden.get("dataset") or "").strip().lower()
            is_hotpotqa = (w_ds == "hotpotqa") or (g_ds == "hotpotqa") or (DATASET == "hotpotqa")
            is_musique = (w_ds == "musique") or (g_ds == "musique") or (DATASET == "musique")
            is_alfworld = (w_ds == "alfworld") or (g_ds == "alfworld") or (DATASET == "alfworld")

            if is_hotpotqa:
                diff = hotpotqa_diff(w.get("code", "") or "", golden.get("code", "") or "", max_lines=60)
            elif is_musique:
                diff = musique_diff(w.get("code", "") or "", golden.get("code", "") or "", max_lines=80)
            elif is_alfworld:
                diff = alfworld_diff(w.get("code", "") or "", golden.get("code", "") or "", max_lines=80)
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
            if PERSIST_GRAPH:
                graph_store.save_fixed_by(edge)

    def retrieve_hint_for_attempt(
        self,
        task_id: str,
        prompt_text: str,
        task_type: str = "",
    ) -> Tuple[str, float, Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()

        HINT_MAX_ITEMS = int(getattr(config, "HINT_MAX_ITEMS", 5))
        FIX_MAX_DIFF_LINES = int(getattr(config, "FIX_MAX_DIFF_LINES", 80))
        MAX_FIX_SRC = int(getattr(config, "MAX_FIX_SRC", 1))
        INCLUDE_FIX_DST = bool(getattr(config, "INCLUDE_FIX_DST", False))

        ANCHOR_MAX_CASES = int(getattr(config, "ANCHOR_MAX_CASES", 1))
        SIM_BRIDGE_K = int(getattr(config, "SIM_BRIDGE_K", 5))

        if len(self.faiss.case_ids) == 0 or len(self.case_by_id) == 0:
            t1 = time.perf_counter()
            return "", (t1 - t0) * 1000.0, {"n_hint_cases": 0, "hint_case_ids": []}, self.graph_stats()

        base_topk = int(getattr(config, "TOPK", 10))
        search_k = base_topk
        if DATASET == "alfworld":
            search_k = min(len(self.case_by_id), max(base_topk * 10, 100))
        nn = self.faiss.search(prompt_text, k=search_k)
        seed_ids_q_with_scores = [(cid, float(s)) for cid, s in nn if cid in self.case_by_id]
        task_type_norm = str(task_type or "").strip().lower()
        if DATASET == "alfworld" and task_type_norm:
            typed = [
                (cid, score)
                for cid, score in seed_ids_q_with_scores
                if str(self.case_by_id[cid].get("task_type") or "").strip().lower() == task_type_norm
            ]
            if typed:
                seed_ids_q_with_scores = typed
        seed_ids_q_with_scores = seed_ids_q_with_scores[:base_topk]
        seed_ids_q = [cid for cid, _ in seed_ids_q_with_scores]

        anchor_case_ids = _select_anchor_case_ids(
            task_id=task_id,
            task_to_case_ids=self.task_to_case_ids,
            case_by_id=self.case_by_id,
            max_items=ANCHOR_MAX_CASES,
        )

        seed_score: Dict[str, float] = {}
        for cid, s in seed_ids_q_with_scores:
            prev = seed_score.get(cid)
            if prev is None or s > prev:
                seed_score[cid] = s

        seed_ids_task = _bridge_seeds_from_similar_to_with_scores(
            anchor_case_ids=anchor_case_ids,
            similar_adj=self.similar_adj,
            case_by_id=self.case_by_id,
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

        score_map = _compute_source_scores(
            seed_ids_q_with_scores=seed_ids_q_with_scores,
            seed_ids_task=seed_ids_task,
            similar_adj=self.similar_adj,
            sim_hop1_k=int(getattr(config, "SIM_HOP1_K", 5)),
        )
        for cid, s in seed_score.items():
            prev = score_map.get(cid)
            if prev is None or s > float(prev):
                score_map[cid] = float(s)

        source_cases = _dedup_case_list(C_task + C_sim)
        if DATASET == "alfworld" and task_type_norm:
            same_type = [
                c for c in source_cases
                if str(c.get("task_type") or "").strip().lower() == task_type_norm
            ]
            if same_type:
                source_cases = same_type

            # Include same-type successful cases as positive phase patterns even
            # when the top semantic neighborhood is dominated by failures.
            present = {c.get("case_id") for c in source_cases}
            for c in self.case_by_id.values():
                if (
                    c.get("zone") == "golden"
                    and str(c.get("task_type") or "").strip().lower() == task_type_norm
                    and c.get("case_id") not in present
                ):
                    source_cases.append(c)
        source_cases = _sort_cases_by_score(source_cases, score_map)

        fix_dst_cases = _dedup_case_list(C_fix)
        if DATASET == "alfworld":
            shown_cases = _select_alfworld_balanced_cases(
                source_ranked=source_cases,
                fix_dst_cases=fix_dst_cases,
                fixed_by_map=self.fixed_by_map,
                max_items=HINT_MAX_ITEMS,
            )
        else:
            shown_cases = _merge_fixsrc_then_fill(
                source_ranked=source_cases,
                fix_dst_cases=fix_dst_cases,
                fixed_by_map=self.fixed_by_map,
                case_by_id=self.case_by_id,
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
            "n_source_cases": len(source_cases),
            "n_hint_cases": len(shown_cases),
            "hint_case_ids": [c.get("case_id") for c in shown_cases if c.get("case_id")],
            "anchor_case_ids": anchor_case_ids,
            "task_type": task_type_norm,
        }
        return memory_hint, (t1 - t0) * 1000.0, debug, self.graph_stats()

    def graph_stats(self) -> Dict[str, Any]:
        n_task_nodes = len(self.task_to_case_ids)
        n_edges = self.n_sim_edges + self.n_fixed_edges + self.n_contains_edges
        return {
            "n_cases": self.n_cases,
            "n_case_nodes": self.n_cases,
            "n_golden_case_nodes": self.n_golden_cases,
            "n_warning_case_nodes": self.n_warning_cases,
            "n_task_nodes": n_task_nodes,
            "n_nodes": self.n_cases + n_task_nodes,
            "n_sim_edges": self.n_sim_edges,
            "n_fixed_edges": self.n_fixed_edges,
            "n_contains_edges": self.n_contains_edges,
            "n_edges": n_edges,
        }

    def update_after_attempt(self, task_id: str, prompt_text: str, trial: Dict[str, Any]) -> Dict[str, Any]:
        # make_case builds prompt-aware QA failure signatures.  Attach the
        # prompt before case construction (not only to the returned case), or
        # HotpotQA graph warnings collapse to q=unknown.
        trial_for_case = dict(trial)
        trial_for_case["prompt"] = prompt_text
        c = make_case(trial_for_case)
        c["prompt"] = prompt_text
        c["task_id"] = task_id
        if (trial.get("dataset") or "").strip():
            c["dataset"] = (trial.get("dataset") or "").strip().lower()

        self.add_case_online(c)

        created_at = int(time.time())
        self.add_contains(task_id=task_id, case_id=c["case_id"], created_at=created_at)
        self.add_fixed_by_if_any(task_id)
        return {"new_case_id": c["case_id"], "zone": c.get("zone")}




# ============================================================
# Group configuration (NO ENV surprises)
# ============================================================
DEFAULT_GROUPS = [
    # "No-Memory",
    "Reflexion",
    "a-mem",
    "reasoningbank",
    "flat-memory",
    "se-agent-lite",
    "se-agent-lite-revision",
    "ours",
    "ours-reflexion",
    "ours-revision",
    "ours-se",
]

_GROUPS_RAW = os.getenv("EXG_GROUPS", "").strip()
GROUPS = [g.strip() for g in _GROUPS_RAW.split(",") if g.strip()] if _GROUPS_RAW else DEFAULT_GROUPS

GROUP_CFG: Dict[str, Dict[str, Any]] = {
    "No-Memory": {
        "use_graph": False,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": False,
    },
    "Reflexion": {
        "use_graph": False,
        "use_amem": False,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": True,
    },
    "a-mem": {
        "use_graph": False,
        "use_amem": True,
        "use_reasoningbank": False,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": False,
    },
    "reasoningbank": {
        "use_graph": False,
        "use_amem": False,
        "use_reasoningbank": True,
        "use_flat_memory": False,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": False,
    },
    "flat-memory": {
        "use_graph": False,
        "use_amem": False,
        "use_reasoningbank": False,
        "use_flat_memory": True,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": False,
    },
    "se-agent-lite": {
        "use_graph": False,
        "use_amem": False,
        "attempt2_gen": False,
        "use_revision": True,
        "use_alt": True,
        "use_recombine": True,
        "revision_uses_graph_hint": False,
        "enforce_full_se": True,
        "use_reflexion": False,
    },
    "se-agent-lite-revision": {
        "use_graph": False,
        "use_amem": False,
        "attempt2_gen": False,
        "use_revision": True,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": False,
    },
    "ours": {
        "use_graph": True,
        "use_amem": False,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": False,
    },
    "ours-reflexion": {
        "use_graph": True,
        "use_amem": False,
        "attempt2_gen": True,
        "use_revision": False,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": False,
        "enforce_full_se": False,
        "use_reflexion": True,
    },
    "ours-revision": {
        "use_graph": True,
        "use_amem": False,
        "attempt2_gen": False,
        "use_revision": True,
        "use_alt": False,
        "use_recombine": False,
        "revision_uses_graph_hint": True,
        "enforce_full_se": False,
        "revision_mode": "strong",
        "use_reflexion": False,
    },
    "ours-se": {
        "use_graph": True,
        "use_amem": False,
        "attempt2_gen": False,
        "use_revision": True,
        "use_alt": True,
        "use_recombine": True,
        "revision_uses_graph_hint": True,
        "enforce_full_se": True,
        "revision_mode": "se",
        "use_reflexion": False,
    },
}

def _init_metrics(group: str) -> Dict[str, Any]:
    return {
        "group": group,
        "run_id": RUN_ID,
        "dataset": DATASET,
        "n": 0,

        "pass_at_1": 0,
        "pass_at_2": 0,

        "avg_attempts": 0.0,
        "avg_time_ms": 0.0,
        "avg_retrieval_ms": 0.0,
        "avg_gen_ms": 0.0,
        "avg_reflection_ms": 0.0,
        "avg_memory_ms": 0.0,
        "avg_total_llm_ms": 0.0,

        "llm_calls_total": 0,
        "llm_calls_gen": 0,
        "llm_calls_memory": 0,

        "llm_calls_reflection": 0,

        "llm_calls_se_revision": 0,
        "llm_calls_se_alt": 0,
        "llm_calls_se_recombine": 0,

        "llm_calls_strong_revision": 0,

        "sum_se_revision_input_tokens": 0,
        "sum_se_revision_output_tokens": 0,
        "sum_se_alt_input_tokens": 0,
        "sum_se_alt_output_tokens": 0,
        "sum_se_recombine_input_tokens": 0,
        "sum_se_recombine_output_tokens": 0,

        "sum_strong_revision_input_tokens": 0,
        "sum_strong_revision_output_tokens": 0,

        "sum_input_tokens": 0,
        "sum_output_tokens": 0,

        "sum_reflection_input_tokens": 0,
        "sum_reflection_output_tokens": 0,
        "sum_memory_input_tokens": 0,
        "sum_memory_output_tokens": 0,
        "sum_total_input_tokens": 0,
        "sum_total_output_tokens": 0,

        "fail_syntax": 0,
        "fail_assert": 0,
        "fail_timeout": 0,
        "fail_exception": 0,
        "fail_parse_error": 0,
        "fail_invalid_action": 0,
        "fail_missing_precondition": 0,
        "fail_inventory_mismatch": 0,
        "fail_invalid_appliance": 0,
        "fail_goal_mismatch": 0,
        "fail_grounding_mismatch": 0,
        "fail_judge_error": 0,
        "fail_wrong_answer": 0,
        "fail_wrong_support": 0,
        "fail_both_wrong": 0,
        "fail_unknown": 0,

        "retry_used_tasks": 0,
        "retry_success_tasks": 0,

        "fix_hit_tasks": 0,
        "fix_help_tasks": 0,
        "warn_hit_tasks": 0,
        "warn_help_tasks": 0,

        "avg_graph_cases": 0.0,
        "avg_graph_sim_edges": 0.0,
        "avg_graph_fixed_edges": 0.0,
        "avg_graph_contains_edges": 0.0,
        "avg_flat_cases": 0.0,
        "avg_flat_golden_cases": 0.0,
        "avg_flat_warning_cases": 0.0,
        "avg_flat_graph_edges": 0.0,
        "avg_flat_fixed_by_edges": 0.0,
        "avg_amem_notes": 0.0,
        "avg_amem_links": 0.0,
        "avg_amem_evolved_neighbors": 0.0,
        "avg_reasoningbank_entries": 0.0,
        "avg_reasoningbank_items": 0.0,
    }

def _acc_fail(metrics: Dict[str, Any], failure_type: str) -> None:
    ft = (failure_type or "unknown").lower()
    if ft == "syntax":
        metrics["fail_syntax"] += 1
    elif ft == "assert":
        metrics["fail_assert"] += 1
    elif ft == "timeout":
        metrics["fail_timeout"] += 1
    elif ft == "exception":
        metrics["fail_exception"] += 1
    elif ft == "parse_error":
        metrics["fail_parse_error"] += 1
    elif ft == "invalid_action":
        metrics["fail_invalid_action"] += 1
    elif ft == "missing_precondition":
        metrics["fail_missing_precondition"] += 1
    elif ft == "inventory_mismatch":
        metrics["fail_inventory_mismatch"] += 1
    elif ft == "invalid_appliance":
        metrics["fail_invalid_appliance"] += 1
    elif ft == "goal_mismatch":
        metrics["fail_goal_mismatch"] += 1
    elif ft == "grounding_mismatch":
        metrics["fail_grounding_mismatch"] += 1
    elif ft == "judge_error":
        metrics["fail_judge_error"] += 1
    elif ft == "wrong_answer":
        metrics["fail_wrong_answer"] += 1
    elif ft == "wrong_support":
        metrics["fail_wrong_support"] += 1
    elif ft == "both_wrong":
        metrics["fail_both_wrong"] += 1
    else:
        metrics["fail_unknown"] += 1

def _finalize_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    n = max(int(m["n"]), 1)
    m["pass_at_1"] /= n
    m["pass_at_2"] /= n
    m["avg_attempts"] /= n
    m["avg_time_ms"] /= n
    m["avg_retrieval_ms"] /= n
    m["avg_gen_ms"] /= n
    m["avg_reflection_ms"] /= n
    m["avg_memory_ms"] /= n
    m["avg_total_llm_ms"] /= n
    m["avg_graph_cases"] /= n
    m["avg_graph_sim_edges"] /= n
    m["avg_graph_fixed_edges"] /= n
    m["avg_graph_contains_edges"] /= n
    m["avg_flat_cases"] /= n
    m["avg_flat_golden_cases"] /= n
    m["avg_flat_warning_cases"] /= n
    m["avg_flat_graph_edges"] /= n
    m["avg_flat_fixed_by_edges"] /= n
    m["avg_amem_notes"] /= n
    m["avg_amem_links"] /= n
    m["avg_amem_evolved_neighbors"] /= n
    m["avg_reasoningbank_entries"] /= n
    m["avg_reasoningbank_items"] /= n
    return m

def _read_jsonl_records(path: str) -> List[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _resume_enabled() -> bool:
    return bool(int(os.getenv("RESUME_ONLINE", "0")))


def _token_acc(metrics: Dict[str, Any], usage: Dict[str, Any], prefix: str) -> None:
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    metrics["sum_total_input_tokens"] += in_tok
    metrics["sum_total_output_tokens"] += out_tok
    if prefix == "gen":
        metrics["sum_input_tokens"] += in_tok
        metrics["sum_output_tokens"] += out_tok
    elif prefix == "se_revision":
        metrics["sum_se_revision_input_tokens"] += in_tok
        metrics["sum_se_revision_output_tokens"] += out_tok
    elif prefix == "se_alt":
        metrics["sum_se_alt_input_tokens"] += in_tok
        metrics["sum_se_alt_output_tokens"] += out_tok
    elif prefix == "se_recombine":
        metrics["sum_se_recombine_input_tokens"] += in_tok
        metrics["sum_se_recombine_output_tokens"] += out_tok
    elif prefix == "strong_revision":
        metrics["sum_strong_revision_input_tokens"] += in_tok
        metrics["sum_strong_revision_output_tokens"] += out_tok
    elif prefix == "reflection":
        metrics["sum_reflection_input_tokens"] += in_tok
        metrics["sum_reflection_output_tokens"] += out_tok
    elif prefix == "memory":
        metrics["sum_memory_input_tokens"] += in_tok
        metrics["sum_memory_output_tokens"] += out_tok


def _same_run_group(record: Dict[str, Any], group_name: str) -> bool:
    return (
        record.get("run_id") == RUN_ID
        and record.get("dataset") == DATASET
        and record.get("group") == group_name
    )


def _completed_summaries(group_name: str) -> List[Dict[str, Any]]:
    by_task: Dict[str, Dict[str, Any]] = {}
    for rec in _read_jsonl_records(TASK_SUMMARY_PATH):
        if not _same_run_group(rec, group_name):
            continue
        task_id = str(rec.get("task_id", ""))
        if task_id:
            by_task[task_id] = rec
    return sorted(by_task.values(), key=lambda r: int(r.get("task_idx", 10**12) or 10**12))


def _normal_trials_for_completed(group_name: str, completed_task_ids: set) -> List[Dict[str, Any]]:
    # A process can stop after appending a trial but before appending its task
    # summary. If that task is rerun, the append-only log then contains two
    # records with the same (task_id, attempt_id). Keep the newest record so a
    # later resume does not restore or count the interrupted attempt twice.
    by_attempt: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for rec in _read_jsonl_records(TRIALS_EVAL_PATH):
        if not _same_run_group(rec, group_name):
            continue
        if rec.get("event"):
            continue
        if rec.get("task_id") not in completed_task_ids:
            continue
        if "code" not in rec or not isinstance(rec.get("feedback"), dict):
            continue
        try:
            key = (str(rec.get("task_id", "")), int(rec.get("attempt_id", 0) or 0))
        except (TypeError, ValueError):
            continue
        by_attempt[key] = rec
    return list(by_attempt.values())


def _trial_events_for_completed(group_name: str, completed_task_ids: set) -> List[Dict[str, Any]]:
    by_event: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for rec in _read_jsonl_records(TRIALS_EVAL_PATH):
        if not _same_run_group(rec, group_name):
            continue
        if not rec.get("event"):
            continue
        if rec.get("task_id") not in completed_task_ids:
            continue
        try:
            key = (
                str(rec.get("task_id", "")),
                int(rec.get("attempt_id", 0) or 0),
                str(rec.get("event", "")),
            )
        except (TypeError, ValueError):
            continue
        by_event[key] = rec
    return list(by_event.values())


def _events_by_task_attempt(events: List[Dict[str, Any]], event_name: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for ev in events:
        if ev.get("event") != event_name:
            continue
        try:
            key = (str(ev.get("task_id", "")), int(ev.get("attempt_id", 0) or 0))
        except Exception:
            continue
        out[key] = ev
    return out


def _accumulate_summary_metrics(metrics: Dict[str, Any], cfg: Dict[str, Any], summary: Dict[str, Any]) -> None:
    passed_first = bool(summary.get("passed_at_1", False))
    passed_any = bool(summary.get("passed_at_2", False))
    attempts_used = int(summary.get("attempts_used", 0) or 0)

    metrics["n"] += 1
    metrics["pass_at_1"] += int(passed_first)
    metrics["pass_at_2"] += int(passed_any)
    metrics["avg_attempts"] += float(attempts_used)
    metrics["avg_time_ms"] += float(summary.get("total_time_ms", 0.0) or 0.0)
    metrics["avg_retrieval_ms"] += float(summary.get("total_retrieval_ms", 0.0) or 0.0)
    metrics["avg_gen_ms"] += float(summary.get("total_gen_ms", 0.0) or 0.0)
    metrics["avg_reflection_ms"] += float(summary.get("total_op_ms", 0.0) or 0.0)
    metrics["avg_memory_ms"] += float(summary.get("total_memory_ms", 0.0) or 0.0)
    metrics["avg_total_llm_ms"] += float(summary.get("total_gen_ms", 0.0) or 0.0) + float(summary.get("total_op_ms", 0.0) or 0.0) + float(summary.get("total_memory_ms", 0.0) or 0.0)

    if attempts_used >= 2:
        metrics["retry_used_tasks"] += 1
    if (not passed_first) and passed_any:
        metrics["retry_success_tasks"] += 1

    if cfg.get("use_graph", False):
        if summary.get("task_fix_hit_cross", False):
            metrics["fix_hit_tasks"] += 1
        if summary.get("task_fix_help_cross", False):
            metrics["fix_help_tasks"] += 1
        if summary.get("task_warn_hit_cross", False):
            metrics["warn_hit_tasks"] += 1
        if summary.get("task_warn_help_cross", False):
            metrics["warn_help_tasks"] += 1
        graph_stats = summary.get("graph_stats", {}) or {}
        metrics["avg_graph_cases"] += float(graph_stats.get("n_cases", 0.0) or 0.0)
        metrics["avg_graph_sim_edges"] += float(graph_stats.get("n_sim_edges", 0.0) or 0.0)
        metrics["avg_graph_fixed_edges"] += float(graph_stats.get("n_fixed_edges", 0.0) or 0.0)
        metrics["avg_graph_contains_edges"] += float(graph_stats.get("n_contains_edges", 0.0) or 0.0)

    if cfg.get("use_flat_memory", False):
        flat_stats = summary.get("flat_memory_stats", {}) or {}
        metrics["avg_flat_cases"] += float(flat_stats.get("n_cases", 0.0) or 0.0)
        metrics["avg_flat_golden_cases"] += float(flat_stats.get("n_golden_cases", 0.0) or 0.0)
        metrics["avg_flat_warning_cases"] += float(flat_stats.get("n_warning_cases", 0.0) or 0.0)
        metrics["avg_flat_graph_edges"] += float(flat_stats.get("n_graph_edges", 0.0) or 0.0)
        metrics["avg_flat_fixed_by_edges"] += float(flat_stats.get("n_fixed_by_edges", 0.0) or 0.0)

    if cfg.get("use_amem", False):
        amem_stats = summary.get("amem_stats", {}) or {}
        metrics["avg_amem_notes"] += float(amem_stats.get("n_notes", 0.0) or 0.0)
        metrics["avg_amem_links"] += float(amem_stats.get("n_links", 0.0) or 0.0)
        metrics["avg_amem_evolved_neighbors"] += float(amem_stats.get("n_evolved_neighbors", 0.0) or 0.0)

    if cfg.get("use_reasoningbank", False):
        rb_stats = summary.get("reasoningbank_stats", {}) or {}
        metrics["avg_reasoningbank_entries"] += float(rb_stats.get("n_entries", 0.0) or 0.0)
        metrics["avg_reasoningbank_items"] += float(rb_stats.get("n_items", 0.0) or 0.0)


def _accumulate_trial_metrics(metrics: Dict[str, Any], trials: List[Dict[str, Any]], events: List[Dict[str, Any]]) -> None:
    for rec in trials:
        metrics["llm_calls_total"] += 1
        metrics["llm_calls_gen"] += 1
        _token_acc(metrics, rec.get("usage", {}) or {}, "gen")
        fb = rec.get("feedback", {}) or {}
        if not bool(fb.get("passed", False)):
            _acc_fail(metrics, fb.get("failure_type", "unknown"))

    for ev in events:
        event_name = ev.get("event")
        usage = ev.get("usage", {}) or {}
        if event_name == "reflection":
            metrics["llm_calls_total"] += 1
            metrics["llm_calls_reflection"] += 1
            _token_acc(metrics, usage, "reflection")
        elif event_name == "se_revision":
            metrics["llm_calls_total"] += 1
            metrics["llm_calls_se_revision"] += 1
            _token_acc(metrics, usage, "se_revision")
        elif event_name == "ours_revision":
            metrics["llm_calls_total"] += 1
            metrics["llm_calls_strong_revision"] += 1
            _token_acc(metrics, usage, "strong_revision")
        elif event_name == "se_alt_sample":
            metrics["llm_calls_total"] += 1
            metrics["llm_calls_se_alt"] += 1
            _token_acc(metrics, usage, "se_alt")
        elif event_name == "se_recombine":
            metrics["llm_calls_total"] += 1
            metrics["llm_calls_se_recombine"] += 1
            _token_acc(metrics, usage, "se_recombine")
        elif event_name == "amem_update":
            calls = int(ev.get("llm_calls", 0) or 0)
            if calls <= 0:
                calls = 1 + int(float(ev.get("link_ms", 0.0) or 0.0) > 0.0)
            metrics["llm_calls_total"] += calls
            metrics["llm_calls_memory"] += calls
            _token_acc(metrics, usage, "memory")
        elif event_name == "reasoningbank_update":
            calls = int(ev.get("llm_calls", 0) or 1)
            metrics["llm_calls_total"] += calls
            metrics["llm_calls_memory"] += calls
            _token_acc(metrics, usage, "memory")


def _restore_amem_state(
    amem_state: OnlineAMemState,
    problems: Dict[str, Any],
    trials: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    summaries: List[Dict[str, Any]],
) -> None:
    update_by_key = _events_by_task_attempt(events, "amem_update")
    for rec in trials:
        task_id = str(rec.get("task_id", ""))
        if task_id not in problems:
            continue
        try:
            attempt_id = int(rec.get("attempt_id", 0) or 0)
        except Exception:
            continue
        prompt_text = str(problems[task_id].get("prompt", ""))
        trial = dict(rec)
        trial["prompt"] = prompt_text
        trial["feedback"] = _safe_feedback_for_memory(rec.get("feedback", {}) or {})
        case = make_case(trial)
        case["prompt"] = prompt_text
        case["task_id"] = task_id

        ev = update_by_key.get((task_id, attempt_id), {})
        for evolved in ev.get("evolved_notes", []) or []:
            if isinstance(evolved, dict) and evolved.get("note_id"):
                amem_state.note_by_id[str(evolved["note_id"])] = dict(evolved)

        note_obj = ev.get("note")
        if isinstance(note_obj, dict) and note_obj.get("note_id"):
            note = dict(note_obj)
            note_id = str(note["note_id"])
        else:
            note_id = str(ev.get("new_note_id") or ("amem_" + case["case_id"]))
            note = {
                "note_id": note_id,
                "task_id": task_id,
                "attempt_id": case.get("attempt_id"),
                "outcome": "success" if case.get("zone") == "golden" else "failure",
                "content": amem_state._note_text_from_case(case),
                "keywords": [],
                "context": _clip_text(rec.get("code", "") or "", 240),
                "tags": [],
                "created_at": case.get("created_at"),
            }
        link_ids = [str(x) for x in (ev.get("link_note_ids", []) or note.get("links", []) or [])]
        note["links"] = link_ids
        amem_state.note_by_id[note_id] = note
        amem_state.links[note_id] = link_ids

    amem_state.n_notes = len(amem_state.note_by_id)
    amem_state.n_links = sum(len(v or []) for v in amem_state.links.values())
    if summaries:
        last_stats = summaries[-1].get("amem_stats", {}) or {}
        amem_state.n_evolved_neighbors = int(last_stats.get("n_evolved_neighbors", amem_state.n_evolved_neighbors) or 0)
    amem_state._rebuild_faiss()


def _restore_reasoningbank_state(
    rb_state: OnlineReasoningBankState,
    problems: Dict[str, Any],
    trials: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
) -> None:
    update_by_key = _events_by_task_attempt(events, "reasoningbank_update")
    cases = []
    for rec in trials:
        task_id = str(rec.get("task_id", ""))
        if task_id not in problems:
            continue
        try:
            attempt_id = int(rec.get("attempt_id", 0) or 0)
        except Exception:
            continue
        ev = update_by_key.get((task_id, attempt_id), {})
        if not ev:
            continue
        prompt_text = str(problems[task_id].get("prompt", ""))
        trial = dict(rec)
        trial["prompt"] = prompt_text
        trial["feedback"] = _safe_feedback_for_memory(rec.get("feedback", {}) or {})
        case = make_case(trial)
        outcome = "success" if case.get("zone") == "golden" else "failure"
        fb = trial.get("feedback", {}) or {}
        trajectory = rb_state._trajectory_text(prompt_text, rec.get("code", "") or "", fb, outcome)
        entry_id = str(ev.get("new_entry_id") or ("reasoningbank_" + case["case_id"]))
        entry = {
            "entry_id": entry_id,
            "task_id": task_id,
            "attempt_id": case.get("attempt_id"),
            "outcome": outcome,
            "query": _clip_text(prompt_text, 2400),
            "trajectory": trajectory,
            "memory_items": ev.get("memory_items", []) or [],
            "created_at": case.get("created_at"),
        }
        rb_state.entry_by_id[entry_id] = entry
        cases.append({"case_id": entry_id, "text": rb_state._entry_search_text(entry)})
    if cases:
        rb_state.faiss.add_cases(cases, text_fn=lambda c: c["text"])
    rb_state.n_entries = len(rb_state.entry_by_id)
    rb_state.n_items = sum(len(e.get("memory_items", []) or []) for e in rb_state.entry_by_id.values())


def _restore_flat_memory_state(
    flat_memory_state: OnlineFlatCaseMemoryState,
    problems: Dict[str, Any],
    trials: List[Dict[str, Any]],
) -> None:
    for rec in trials:
        task_id = str(rec.get("task_id", ""))
        if task_id not in problems:
            continue
        problem = problems[task_id]
        prompt_text = str(problem.get("prompt", ""))
        trial = {
            "created_at": rec.get("created_at") or int(time.time()),
            "dataset": DATASET,
            "prompt": prompt_text,
            "task_id": task_id,
            "attempt_id": rec.get("attempt_id"),
            "task_type": rec.get("task_type") or problem.get("task_type", ""),
            "difficulty": rec.get("difficulty") or problem.get("difficulty", ""),
            "num_steps": rec.get("num_steps", problem.get("num_steps")),
            "code": rec.get("code", ""),
            "feedback": _safe_feedback_for_memory(rec.get("feedback", {}) or {}),
        }
        flat_memory_state.update_after_attempt(task_id=task_id, prompt_text=prompt_text, trial=trial)


def _restore_ours_state(
    ours_state: OnlineOursState,
    problems: Dict[str, Any],
    trials: List[Dict[str, Any]],
) -> None:
    global PERSIST_GRAPH
    old_persist = PERSIST_GRAPH
    PERSIST_GRAPH = False
    try:
        for rec in trials:
            task_id = str(rec.get("task_id", ""))
            if task_id not in problems:
                continue
            problem = problems[task_id]
            prompt_text = str(problem.get("prompt", ""))
            trial = {
                "created_at": rec.get("created_at") or int(time.time()),
                "dataset": DATASET,
                "prompt": prompt_text,
                "task_id": task_id,
                "attempt_id": rec.get("attempt_id"),
                "task_type": rec.get("task_type") or problem.get("task_type", ""),
                "difficulty": rec.get("difficulty") or problem.get("difficulty", ""),
                "num_steps": rec.get("num_steps", problem.get("num_steps")),
                "code": rec.get("code", ""),
                "feedback": _safe_feedback_for_memory(rec.get("feedback", {}) or {}),
            }
            ours_state.update_after_attempt(task_id=task_id, prompt_text=prompt_text, trial=trial)
    finally:
        PERSIST_GRAPH = old_persist


def _resume_group_if_available(
    group_name: str,
    problems: Dict[str, Any],
    metrics: Dict[str, Any],
    ours_state: Optional[OnlineOursState],
    flat_memory_state: Optional[OnlineFlatCaseMemoryState],
    amem_state: Optional[OnlineAMemState],
    reasoningbank_state: Optional[OnlineReasoningBankState],
) -> Tuple[set, int, int, int]:
    if not _resume_enabled():
        return set(), 0, 0, 0

    cfg = GROUP_CFG[group_name]
    summaries = _completed_summaries(group_name)
    completed_task_ids = {str(s.get("task_id", "")) for s in summaries if s.get("task_id")}
    if not completed_task_ids:
        print(f"[resume] group={group_name} enabled but no completed task summaries found for run_id={RUN_ID}")
        return set(), 0, 0, 0

    trials = _normal_trials_for_completed(group_name, completed_task_ids)
    events = _trial_events_for_completed(group_name, completed_task_ids)

    for summary in summaries:
        _accumulate_summary_metrics(metrics, cfg, summary)
    _accumulate_trial_metrics(metrics, trials, events)

    if cfg.get("use_graph", False) and ours_state is not None:
        _restore_ours_state(ours_state, problems, trials)
    if cfg.get("use_flat_memory", False) and flat_memory_state is not None:
        _restore_flat_memory_state(flat_memory_state, problems, trials)
    if cfg.get("use_amem", False) and amem_state is not None:
        _restore_amem_state(amem_state, problems, trials, events, summaries)
    if cfg.get("use_reasoningbank", False) and reasoningbank_state is not None:
        _restore_reasoningbank_state(reasoningbank_state, problems, trials, events)

    seen_tasks = int(metrics["n"])
    running_pass1 = int(metrics["pass_at_1"])
    running_pass2 = int(metrics["pass_at_2"])
    next_idx = max([int(s.get("task_idx", 0) or 0) for s in summaries] + [0]) + 1
    print(
        f"[resume] group={group_name} restored completed_tasks={len(completed_task_ids)} "
        f"normal_trials={len(trials)} events={len(events)} next_task_idx~{next_idx}"
    )
    return completed_task_ids, seen_tasks, running_pass1, running_pass2


def _build_revision_msgs(
    mode: str,
    prompt_text: str,
    memory_hint: str,
    failed_code: str,
    fb: Dict[str, Any],
):
    if mode == "strong":
        fb_small = {
            "trace": fb.get("trace", "") or "",
            "failure_type": fb.get("failure_type", "unknown"),
        }
        return build_strong_revision_messages(prompt_text, memory_hint, failed_code, fb_small)

    if memory_hint.strip():
        prompt_text = prompt_text + "\n\n# Memory Hint (use if helpful)\n" + memory_hint.strip()
    return build_se_revision_messages(prompt_text, failed_code, fb)

def _require(condition: bool, msg: str) -> None:
    if not condition:
        raise RuntimeError(msg)

# ===========================
# run_group_online / seeds / main
# ===========================
def run_group_online(
    group_name: str,
    problems: Dict[str, Any],
    task_ids: List[str],
    ours_state: Optional[OnlineOursState] = None,
    flat_memory_state: Optional[OnlineFlatCaseMemoryState] = None,
    amem_state: Optional[OnlineAMemState] = None,
    reasoningbank_state: Optional[OnlineReasoningBankState] = None,
) -> Dict[str, Any]:
    cfg = GROUP_CFG[group_name]
    metrics = _init_metrics(group_name)

    MAX_TRIES = int(getattr(config, "MAX_TRIES", 2))
    ALLOW_RETRY = bool(getattr(config, "ALLOW_RETRY", True))
    curve_every = int(os.getenv("CURVE_EVERY", "20"))

    enforce_full_se = bool(cfg.get("enforce_full_se", False))

    running_pass1 = 0
    running_pass2 = 0
    seen_tasks = 0
    completed_task_ids, seen_tasks, running_pass1, running_pass2 = _resume_group_if_available(
        group_name=group_name,
        problems=problems,
        metrics=metrics,
        ours_state=ours_state,
        flat_memory_state=flat_memory_state,
        amem_state=amem_state,
        reasoningbank_state=reasoningbank_state,
    )

    for task_idx, task_id in enumerate(tqdm(task_ids, desc=f"Online {group_name} [{DATASET}]"), start=1):
        if task_id in completed_task_ids:
            continue

        problem = problems[task_id]
        prompt_text = problem["prompt"]
        task_type = str(problem.get("task_type") or (problem.get("meta") or {}).get("task_type") or "").strip().lower()
        difficulty = str(problem.get("difficulty") or (problem.get("meta") or {}).get("difficulty") or "").strip().lower()
        num_steps = problem.get("num_steps", (problem.get("meta") or {}).get("num_steps"))

        passed_any = False
        passed_first = False
        attempts_used = 0

        total_time_ms = 0
        total_retrieval_ms = 0.0
        total_gen_ms = 0.0
        total_op_ms = 0.0
        total_memory_ms = 0.0

        retry_code: str = ""
        reflection_text: str = ""
        did_se_alt = False
        did_se_recombine = False
        last_failure_signature = ""

        task_fix_hit = False
        task_warn_hit = False
        task_fix_help = False
        task_warn_help = False

        last_graph_stats: Dict[str, Any] = {}
        last_flat_memory_stats: Dict[str, Any] = {}
        last_amem_stats: Dict[str, Any] = {}
        last_reasoningbank_stats: Dict[str, Any] = {}

        for attempt in range(1, MAX_TRIES + 1):
            if attempt > 1 and (not ALLOW_RETRY):
                break
            attempts_used += 1

            memory_hint = ""
            retrieval_ms = 0.0
            ours_debug: Dict[str, Any] = {}
            graph_stats: Dict[str, Any] = {}
            flat_memory_debug: Dict[str, Any] = {}
            flat_memory_stats: Dict[str, Any] = {}
            amem_debug: Dict[str, Any] = {}
            amem_stats: Dict[str, Any] = {}
            reasoningbank_debug: Dict[str, Any] = {}
            reasoningbank_stats: Dict[str, Any] = {}

            attempt_cross_warn = False
            attempt_cross_fix = False

            reflexion_hint = ""
            if cfg.get("use_reflexion", False):
                if attempt == 2 and reflection_text.strip():
                    reflexion_hint = format_reflection_as_hint(reflection_text)

            graph_hint = ""
            if cfg["use_graph"]:
                assert ours_state is not None
                graph_hint, retrieval_ms, ours_debug, graph_stats = ours_state.retrieve_hint_for_attempt(
                    task_id=task_id,
                    prompt_text=prompt_text,
                    task_type=task_type,
                )

            flat_memory_hint = ""
            flat_memory_retrieval_ms = 0.0
            if cfg.get("use_flat_memory", False):
                assert flat_memory_state is not None
                flat_memory_hint, flat_memory_retrieval_ms, flat_memory_debug, flat_memory_stats = (
                    flat_memory_state.retrieve_hint_for_attempt(
                        prompt_text=prompt_text,
                        task_type=task_type,
                        failure_signature=last_failure_signature,
                    )
                )
                last_flat_memory_stats = flat_memory_stats

            amem_hint = ""
            amem_retrieval_ms = 0.0
            if cfg.get("use_amem", False):
                assert amem_state is not None
                amem_hint, amem_retrieval_ms, amem_debug, amem_stats = amem_state.retrieve_hint_for_attempt(
                    prompt_text=prompt_text,
                )
                last_amem_stats = amem_stats

            reasoningbank_hint = ""
            reasoningbank_retrieval_ms = 0.0
            if cfg.get("use_reasoningbank", False):
                assert reasoningbank_state is not None
                reasoningbank_hint, reasoningbank_retrieval_ms, reasoningbank_debug, reasoningbank_stats = (
                    reasoningbank_state.retrieve_hint_for_attempt(prompt_text=prompt_text)
                )
                last_reasoningbank_stats = reasoningbank_stats

            hint_parts = [
                h.strip()
                for h in (graph_hint, flat_memory_hint, amem_hint, reasoningbank_hint, reflexion_hint)
                if h and h.strip()
            ]
            memory_hint = "\n\n".join(hint_parts).strip()
            last_graph_stats = graph_stats

            if cfg["use_graph"]:
                hint_ids = ours_debug.get("hint_case_ids", []) or []
                for cid in hint_ids:
                    c = ours_state.case_by_id.get(cid)
                    if not c:
                        continue
                    if c.get("task_id") == task_id:
                        continue
                    if c.get("zone") == "warning":
                        attempt_cross_warn = True
                        if cid in ours_state.fixed_by_map:
                            attempt_cross_fix = True
                if attempt_cross_warn:
                    task_warn_hit = True
                if attempt_cross_fix:
                    task_fix_hit = True

            total_retrieval_ms += (
                retrieval_ms
                + flat_memory_retrieval_ms
                + amem_retrieval_ms
                + reasoningbank_retrieval_ms
            )

            if attempt == 2 and (not cfg["attempt2_gen"]) and retry_code.strip():
                code = retry_code
                usage = {}
                gen_ms = 0.0
            else:
                t0 = time.perf_counter()
                messages = build_messages(prompt_text, memory_hint, task_type=task_type)
                code, usage, _raw = chat_completion(messages)
                t1 = time.perf_counter()
                gen_ms = (t1 - t0) * 1000.0
                total_gen_ms += gen_ms

                metrics["llm_calls_total"] += 1
                metrics["llm_calls_gen"] += 1
                _token_acc(metrics, usage, "gen")

            # test (switch by dataset)
            fb = _safe_feedback_for_memory(run_problem(problem, code))
            total_time_ms += int(fb.get("time_ms", 0) or 0)

            trial_record = {
                "created_at": now_ts(),
                "run_id": RUN_ID,
                "dataset": DATASET,
                "group": group_name,
                "task_idx": task_idx,
                "task_id": task_id,
                "attempt_id": attempt,
                "memory_hint": memory_hint,
                "code": code,
                "feedback": fb,
                "usage": usage,
                "retrieval_ms": retrieval_ms,
                "flat_memory_retrieval_ms": flat_memory_retrieval_ms,
                "gen_ms": gen_ms,
                "ours_debug": ours_debug if cfg["use_graph"] else {},
                "graph_stats": graph_stats if cfg["use_graph"] else {},
                "flat_memory_debug": flat_memory_debug if cfg.get("use_flat_memory", False) else {},
                "flat_memory_stats": flat_memory_stats if cfg.get("use_flat_memory", False) else {},
                "amem_debug": amem_debug if cfg.get("use_amem", False) else {},
                "amem_stats": amem_stats if cfg.get("use_amem", False) else {},
                "reasoningbank_debug": reasoningbank_debug if cfg.get("use_reasoningbank", False) else {},
                "reasoningbank_stats": reasoningbank_stats if cfg.get("use_reasoningbank", False) else {},
                "attempt_cross_warn": attempt_cross_warn if cfg["use_graph"] else False,
                "attempt_cross_fix": attempt_cross_fix if cfg["use_graph"] else False,
            }
            if task_type:
                trial_record["task_type"] = task_type
            if difficulty:
                trial_record["difficulty"] = difficulty
            if num_steps is not None:
                trial_record["num_steps"] = num_steps

            # -------- NEW: sanitize support_titles in trials (HotpotQA safety net) --------
            if "pred_support_titles" in trial_record:
                trial_record["pred_support_titles"] = _normalize_support_titles(
                    trial_record.get("pred_support_titles")
                )
            if "support_titles" in trial_record:
                trial_record["support_titles"] = _normalize_support_titles(
                    trial_record.get("support_titles")
                )

            append_jsonl(TRIALS_EVAL_PATH, trial_record)


            if cfg["use_graph"]:
                assert ours_state is not None
                ours_state.update_after_attempt(
                    task_id=task_id,
                    prompt_text=prompt_text,
                    trial={
                        "created_at": int(time.time()),
                        "dataset": DATASET,
                        "prompt": prompt_text,
                        "task_id": task_id,
                        "attempt_id": attempt,
                        "task_type": task_type,
                        "difficulty": difficulty,
                        "num_steps": num_steps,
                        "code": code,
                        "feedback": {
                            "passed": bool(fb.get("passed", False)),
                            "trace": fb.get("trace", "") or "",
                            "failure_type": fb.get("failure_type", "unknown"),
                        },
                    },
                )

            if cfg.get("use_flat_memory", False):
                assert flat_memory_state is not None
                flat_memory_update = flat_memory_state.update_after_attempt(
                    task_id=task_id,
                    prompt_text=prompt_text,
                    trial={
                        "created_at": int(time.time()),
                        "dataset": DATASET,
                        "prompt": prompt_text,
                        "task_id": task_id,
                        "attempt_id": attempt,
                        "task_type": task_type,
                        "difficulty": difficulty,
                        "num_steps": num_steps,
                        "code": code,
                        "feedback": {
                            "passed": bool(fb.get("passed", False)),
                            "trace": fb.get("trace", "") or "",
                            "failure_type": fb.get("failure_type", "unknown"),
                        },
                    },
                )
                last_flat_memory_stats = flat_memory_update.get("stats", {}) or {}
                last_failure_signature = flat_memory_update.get("failure_signature", "") or ""

            if cfg.get("use_amem", False):
                assert amem_state is not None
                amem_update = amem_state.update_after_attempt(
                    task_id=task_id,
                    prompt_text=prompt_text,
                    trial={
                        "created_at": int(time.time()),
                        "dataset": DATASET,
                        "prompt": prompt_text,
                        "task_id": task_id,
                        "attempt_id": attempt,
                        "task_type": task_type,
                        "difficulty": difficulty,
                        "num_steps": num_steps,
                        "code": code,
                        "feedback": {
                            "passed": bool(fb.get("passed", False)),
                            "trace": fb.get("trace", "") or "",
                            "failure_type": fb.get("failure_type", "unknown"),
                        },
                    },
                )
                total_memory_ms += float(amem_update.get("memory_ms", 0.0) or 0.0)
                metrics["llm_calls_total"] += int(amem_update.get("llm_calls", 0) or 0)
                metrics["llm_calls_memory"] += int(amem_update.get("llm_calls", 0) or 0)
                _token_acc(metrics, amem_update.get("usage", {}) or {}, "memory")
                last_amem_stats = amem_update.get("stats", {}) or {}

                append_jsonl(TRIALS_EVAL_PATH, {
                    "created_at": now_ts(),
                    "run_id": RUN_ID,
                    "dataset": DATASET,
                    "group": group_name,
                    "task_idx": task_idx,
                    "task_id": task_id,
                    "attempt_id": attempt,
                    "event": "amem_update",
                    "new_note_id": amem_update.get("new_note_id"),
                    "link_note_ids": amem_update.get("link_note_ids", []),
                    "note": amem_update.get("note", {}),
                    "evolved_notes": amem_update.get("evolved_notes", []),
                    "llm_calls": amem_update.get("llm_calls", 0),
                    "usage": amem_update.get("usage", {}),
                    "memory_ms": amem_update.get("memory_ms", 0.0),
                    "metadata_ms": amem_update.get("metadata_ms", 0.0),
                    "link_ms": amem_update.get("link_ms", 0.0),
                    "amem_stats": last_amem_stats,
                })

            if cfg.get("use_reasoningbank", False):
                assert reasoningbank_state is not None
                reasoningbank_update = reasoningbank_state.update_after_attempt(
                    task_id=task_id,
                    prompt_text=prompt_text,
                    trial={
                        "created_at": int(time.time()),
                        "dataset": DATASET,
                        "prompt": prompt_text,
                        "task_id": task_id,
                        "attempt_id": attempt,
                        "task_type": task_type,
                        "difficulty": difficulty,
                        "num_steps": num_steps,
                        "code": code,
                        "feedback": {
                            "passed": bool(fb.get("passed", False)),
                            "trace": fb.get("trace", "") or "",
                            "failure_type": fb.get("failure_type", "unknown"),
                        },
                    },
                )
                total_memory_ms += float(reasoningbank_update.get("memory_ms", 0.0) or 0.0)
                metrics["llm_calls_total"] += int(reasoningbank_update.get("llm_calls", 0) or 0)
                metrics["llm_calls_memory"] += int(reasoningbank_update.get("llm_calls", 0) or 0)
                _token_acc(metrics, reasoningbank_update.get("usage", {}) or {}, "memory")
                last_reasoningbank_stats = reasoningbank_update.get("stats", {}) or {}

                append_jsonl(TRIALS_EVAL_PATH, {
                    "created_at": now_ts(),
                    "run_id": RUN_ID,
                    "dataset": DATASET,
                    "group": group_name,
                    "task_idx": task_idx,
                    "task_id": task_id,
                    "attempt_id": attempt,
                    "event": "reasoningbank_update",
                    "new_entry_id": reasoningbank_update.get("new_entry_id"),
                    "n_new_items": reasoningbank_update.get("n_new_items", 0),
                    "memory_items": reasoningbank_update.get("memory_items", []),
                    "usage": reasoningbank_update.get("usage", {}),
                    "memory_ms": reasoningbank_update.get("memory_ms", 0.0),
                    "reasoningbank_stats": last_reasoningbank_stats,
                })

            if fb.get("passed", False):
                passed_any = True
                if attempt == 1:
                    passed_first = True
                else:
                    metrics["retry_success_tasks"] += 1

                if cfg["use_graph"]:
                    if attempt_cross_warn:
                        task_warn_help = True
                    if attempt_cross_fix:
                        task_fix_help = True
                break

            _acc_fail(metrics, fb.get("failure_type", "unknown"))

            if cfg.get("use_reflexion", False) and attempt == 1 and (attempt < MAX_TRIES):
                rt0 = time.perf_counter()
                refl_msgs = build_reflection_messages(prompt_text, code, fb)
                refl_text, refl_usage, _refl_raw = chat_completion(refl_msgs)
                rt1 = time.perf_counter()

                reflection_text = (refl_text or "").strip()
                r_ms = (rt1 - rt0) * 1000.0
                total_op_ms += r_ms

                metrics["llm_calls_total"] += 1
                metrics["llm_calls_reflection"] += 1
                _token_acc(metrics, refl_usage, "reflection")

                append_jsonl(TRIALS_EVAL_PATH, {
                    "created_at": now_ts(),
                    "run_id": RUN_ID,
                    "dataset": DATASET,
                    "group": group_name,
                    "task_idx": task_idx,
                    "task_id": task_id,
                    "attempt_id": attempt,
                    "event": "reflection",
                    "reflection_text": reflection_text,
                    "usage": refl_usage,
                    "reflection_ms": r_ms,
                })

            if attempt == 1 and (attempt < MAX_TRIES) and cfg.get("use_revision", False):
                op_hint = ""
                if cfg.get("revision_uses_graph_hint", False):
                    assert ours_state is not None
                    op_hint, op_retr_ms, op_debug, op_gstats = ours_state.retrieve_hint_for_attempt(
                        task_id, prompt_text, task_type=task_type
                    )
                    total_retrieval_ms += float(op_retr_ms)

                rev_mode = cfg.get("revision_mode", "se")
                if group_name == "ours-revision":
                    rev_mode = "strong"

                rt0 = time.perf_counter()
                rev_msgs = _build_revision_msgs(rev_mode, prompt_text, op_hint, code, fb)
                rev_text, rev_usage, _rev_raw = chat_completion(rev_msgs)
                rt1 = time.perf_counter()
                rev_ms = (rt1 - rt0) * 1000.0
                total_op_ms += rev_ms

                revised_code = parse_revision_output(rev_text) if isinstance(rev_text, str) else ""
                if not revised_code.strip():
                    revised_code = (rev_text or "").strip()

                retry_code = revised_code

                metrics["llm_calls_total"] += 1
                if group_name in ("ours-revision",):
                    metrics["llm_calls_strong_revision"] += 1
                    _token_acc(metrics, rev_usage, "strong_revision")
                    event_name = "ours_revision"
                else:
                    metrics["llm_calls_se_revision"] += 1
                    _token_acc(metrics, rev_usage, "se_revision")
                    event_name = "se_revision"

                append_jsonl(TRIALS_EVAL_PATH, {
                    "created_at": now_ts(),
                    "run_id": RUN_ID,
                    "dataset": DATASET,
                    "group": group_name,
                    "task_idx": task_idx,
                    "task_id": task_id,
                    "attempt_id": attempt,
                    "event": event_name,
                    "memory_hint_for_op": op_hint,
                    "revision_raw": (rev_text or "")[:8000],
                    "retry_code": (retry_code or "")[:8000],
                    "usage": rev_usage,
                    "op_ms": rev_ms,
                })

                if cfg.get("use_alt", False) and cfg.get("use_recombine", False):
                    at0 = time.perf_counter()
                    alt_msgs = build_messages(
                        prompt_text,
                        op_hint if cfg.get("revision_uses_graph_hint", False) else "",
                        task_type=task_type,
                    )
                    alt_code, alt_usage, _alt_raw = chat_completion(alt_msgs)
                    at1 = time.perf_counter()
                    alt_ms = (at1 - at0) * 1000.0
                    total_op_ms += alt_ms

                    did_se_alt = True
                    metrics["llm_calls_total"] += 1
                    metrics["llm_calls_se_alt"] += 1
                    _token_acc(metrics, alt_usage, "se_alt")

                    append_jsonl(TRIALS_EVAL_PATH, {
                        "created_at": now_ts(),
                        "run_id": RUN_ID,
                        "dataset": DATASET,
                        "group": group_name,
                        "task_idx": task_idx,
                        "task_id": task_id,
                        "attempt_id": attempt,
                        "event": "se_alt_sample",
                        "memory_hint_for_op": op_hint,
                        "alt_code": (alt_code or "")[:8000],
                        "usage": alt_usage,
                        "op_ms": alt_ms,
                    })

                    recomb_prompt = prompt_text
                    if op_hint.strip():
                        recomb_prompt = recomb_prompt + "\n\n# Memory Hint (use if helpful)\n" + op_hint.strip()

                    ct0 = time.perf_counter()
                    rec_msgs = build_se_recombine_messages(recomb_prompt, retry_code, alt_code, fb)
                    rec_text, rec_usage, _rec_raw = chat_completion(rec_msgs)
                    ct1 = time.perf_counter()
                    rec_ms = (ct1 - ct0) * 1000.0
                    total_op_ms += rec_ms

                    did_se_recombine = True
                    retry_code = (parse_revision_output(rec_text) if isinstance(rec_text, str) else "") or (rec_text or "").strip()

                    metrics["llm_calls_total"] += 1
                    metrics["llm_calls_se_recombine"] += 1
                    _token_acc(metrics, rec_usage, "se_recombine")

                    append_jsonl(TRIALS_EVAL_PATH, {
                        "created_at": now_ts(),
                        "run_id": RUN_ID,
                        "dataset": DATASET,
                        "group": group_name,
                        "task_idx": task_idx,
                        "task_id": task_id,
                        "attempt_id": attempt,
                        "event": "se_recombine",
                        "memory_hint_for_op": op_hint,
                        "retry_code": (retry_code or "")[:8000],
                        "usage": rec_usage,
                        "op_ms": rec_ms,
                    })

                if enforce_full_se:
                    _require(did_se_alt, f"[{group_name}] expected alt_sample but it did not run (task={task_id}).")
                    _require(did_se_recombine, f"[{group_name}] expected recombination but it did not run (task={task_id}).")

            if (not ALLOW_RETRY) or attempt == MAX_TRIES:
                break

        if attempts_used >= 2:
            metrics["retry_used_tasks"] += 1

        append_jsonl(TASK_SUMMARY_PATH, {
            "created_at": now_ts(),
            "run_id": RUN_ID,
            "dataset": DATASET,
            "group": group_name,
            "task_idx": task_idx,
            "task_id": task_id,
            "task_type": task_type,
            "difficulty": difficulty,
            "num_steps": num_steps,
            "passed_at_1": bool(passed_first),
            "passed_at_2": bool(passed_any),
            "attempts_used": attempts_used,
            "total_time_ms": total_time_ms,
            "total_retrieval_ms": total_retrieval_ms,
            "total_gen_ms": total_gen_ms,
            "total_op_ms": total_op_ms,
            "total_memory_ms": total_memory_ms,
            "graph_stats": last_graph_stats if cfg["use_graph"] else {},
            "flat_memory_stats": last_flat_memory_stats if cfg.get("use_flat_memory", False) else {},
            "amem_stats": last_amem_stats if cfg.get("use_amem", False) else {},
            "reasoningbank_stats": last_reasoningbank_stats if cfg.get("use_reasoningbank", False) else {},
            "task_warn_hit_cross": task_warn_hit if cfg["use_graph"] else False,
            "task_fix_hit_cross": task_fix_hit if cfg["use_graph"] else False,
            "task_warn_help_cross": task_warn_help if cfg["use_graph"] else False,
            "task_fix_help_cross": task_fix_help if cfg["use_graph"] else False,
        })

        metrics["n"] += 1
        metrics["pass_at_1"] += int(passed_first)
        metrics["pass_at_2"] += int(passed_any)
        metrics["avg_attempts"] += float(attempts_used)
        metrics["avg_time_ms"] += float(total_time_ms)
        metrics["avg_retrieval_ms"] += float(total_retrieval_ms)
        metrics["avg_gen_ms"] += float(total_gen_ms)
        metrics["avg_reflection_ms"] += float(total_op_ms)
        metrics["avg_memory_ms"] += float(total_memory_ms)
        metrics["avg_total_llm_ms"] += float(total_gen_ms + total_op_ms + total_memory_ms)

        if cfg["use_graph"]:
            if task_fix_hit:
                metrics["fix_hit_tasks"] += 1
            if task_fix_help:
                metrics["fix_help_tasks"] += 1
            if task_warn_hit:
                metrics["warn_hit_tasks"] += 1
            if task_warn_help:
                metrics["warn_help_tasks"] += 1

            assert ours_state is not None
            metrics["avg_graph_cases"] += float(ours_state.n_cases)
            metrics["avg_graph_sim_edges"] += float(ours_state.n_sim_edges)
            metrics["avg_graph_fixed_edges"] += float(ours_state.n_fixed_edges)
            metrics["avg_graph_contains_edges"] += float(ours_state.n_contains_edges)

        if cfg.get("use_flat_memory", False):
            assert flat_memory_state is not None
            flat_stats = flat_memory_state.stats()
            metrics["avg_flat_cases"] += float(flat_stats.get("n_cases", 0.0) or 0.0)
            metrics["avg_flat_golden_cases"] += float(flat_stats.get("n_golden_cases", 0.0) or 0.0)
            metrics["avg_flat_warning_cases"] += float(flat_stats.get("n_warning_cases", 0.0) or 0.0)
            metrics["avg_flat_graph_edges"] += float(flat_stats.get("n_graph_edges", 0.0) or 0.0)
            metrics["avg_flat_fixed_by_edges"] += float(flat_stats.get("n_fixed_by_edges", 0.0) or 0.0)

        if cfg.get("use_amem", False):
            assert amem_state is not None
            metrics["avg_amem_notes"] += float(amem_state.n_notes)
            metrics["avg_amem_links"] += float(amem_state.n_links)
            metrics["avg_amem_evolved_neighbors"] += float(amem_state.n_evolved_neighbors)

        if cfg.get("use_reasoningbank", False):
            assert reasoningbank_state is not None
            metrics["avg_reasoningbank_entries"] += float(reasoningbank_state.n_entries)
            metrics["avg_reasoningbank_items"] += float(reasoningbank_state.n_items)

        seen_tasks += 1
        running_pass1 += int(passed_first)
        running_pass2 += int(passed_any)
        if curve_every > 0 and (seen_tasks % curve_every == 0 or seen_tasks == len(task_ids)):
            append_jsonl(CURVE_PATH, {
                "created_at": now_ts(),
                "run_id": RUN_ID,
                "dataset": DATASET,
                "group": group_name,
                "seen_tasks": seen_tasks,
                "cum_pass_at_1": running_pass1 / max(seen_tasks, 1),
                "cum_pass_at_2": running_pass2 / max(seen_tasks, 1),
            })

    return _finalize_metrics(metrics)



def _parse_seeds() -> List[int]:
    return parse_seeds_from_env(
        default_seeds=getattr(config, "SEEDS", "5"),
        default_base_seed=getattr(config, "BASE_SEED", 0),
        default_n_runs=getattr(config, "N_RUNS", 1),
    )

def _avg_metrics(per_seed: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for seed_metrics in per_seed:
        for m in seed_metrics:
            g = m.get("group", "")
            by_group.setdefault(g, []).append(m)

    avg_out: List[Dict[str, Any]] = []
    for g, lst in by_group.items():
        if not lst:
            continue
        acc: Dict[str, Any] = {"group": g, "run_id": RUN_ID_BASE, "dataset": DATASET, "n_runs": len(lst)}
        keys = set().union(*[set(d.keys()) for d in lst])
        for k in sorted(keys):
            if k in ("group", "run_id"):
                continue
            vals = [d.get(k) for d in lst]
            if all(isinstance(v, (int, float)) for v in vals if v is not None):
                num = [float(v) for v in vals if v is not None]
                acc[k] = sum(num) / max(len(num), 1)
            else:
                acc[k] = vals[0]
        avg_out.append(acc)

    order = {g: i for i, g in enumerate(GROUPS)}
    avg_out.sort(key=lambda d: order.get(d.get("group", ""), 10**9))
    return avg_out

def _new_graph_state(group_cfg: Dict[str, Any]) -> Optional[OnlineOursState]:
    """Create graph memory for graph-enabled online methods."""
    return OnlineOursState() if group_cfg.get("use_graph", False) else None


def main():
    problems = load_problems()
    task_ids = iter_task_ids(problems)
    

    seeds = _parse_seeds()

    print("[dataset]", DATASET)
    print("[run_dir_eval]", RUN_DIR_EVAL)
    print("[run_id_base]", RUN_ID_BASE)
    print("[seeds]", seeds)
    print("[groups]", GROUPS)
    manifest_path = _write_run_manifest()
    print("[run_manifest]", manifest_path)

    all_metrics_per_seed: List[List[Dict[str, Any]]] = []

    for seed in seeds:
        set_global_seed(seed)
        run_id = f"{RUN_ID_BASE}_seed{seed}"
        set_run_paths(run_id)

        print(f"\n[seed_run] seed={seed} run_id={RUN_ID}")

        seed_metrics: List[Dict[str, Any]] = []

        for g in GROUPS:
            group_cfg = GROUP_CFG[g]
            if group_cfg["use_graph"]:
                set_build_paths_for_group(RUN_ID, g)

            ours_state = _new_graph_state(group_cfg)

            flat_memory_state: Optional[OnlineFlatCaseMemoryState] = None
            if group_cfg.get("use_flat_memory", False):
                flat_memory_state = OnlineFlatCaseMemoryState()

            amem_state: Optional[OnlineAMemState] = OnlineAMemState() if group_cfg.get("use_amem", False) else None
            reasoningbank_state: Optional[OnlineReasoningBankState] = (
                OnlineReasoningBankState() if group_cfg.get("use_reasoningbank", False) else None
            )
            m = run_group_online(
                group_name=g,
                problems=problems,
                task_ids=task_ids,
                ours_state=ours_state,
                flat_memory_state=flat_memory_state,
                amem_state=amem_state,
                reasoningbank_state=reasoningbank_state,
            )
            m["seed"] = int(seed)
            seed_metrics.append(m)

        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(seed_metrics, f, ensure_ascii=False, indent=2)

        all_metrics_per_seed.append(seed_metrics)

    avg_metrics = _avg_metrics(all_metrics_per_seed)
    with open(METRICS_PER_SEED_PATH, "w", encoding="utf-8") as f:
        json.dump(all_metrics_per_seed, f, ensure_ascii=False, indent=2)
    with open(METRICS_AVG_PATH, "w", encoding="utf-8") as f:
        json.dump(avg_metrics, f, ensure_ascii=False, indent=2)

    print("\n[avg_metrics]")
    print(json.dumps(avg_metrics, ensure_ascii=False, indent=2))
    print(f"[metrics_avg] {METRICS_AVG_PATH}")
    print(f"[metrics_per_seed] {METRICS_PER_SEED_PATH}")
    if PERSIST_GRAPH:
        print(f"[graph_build_dir_base] {RUN_DIR_BUILD_BASE}")
        print("[graph_build_dir_per_group] persisted only for graph groups per seed-run")

if __name__ == "__main__":
    main()
