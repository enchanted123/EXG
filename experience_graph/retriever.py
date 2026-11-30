# retriever.py
from typing import Dict, Any, List, Tuple, Optional
import re
import ast
import graph_store
import os
import time
import numpy as np
import config
from case_builder import make_case, case_retrieval_text as _case_text_from_case
from index import FaissIndex, load_embedding_model
from llm_client import chat_completion
from logger import _empty_usage, _add_usage
from prompt import (
    _clip_text, _parse_json_obj, _parse_reasoningbank_items,
    build_amem_metadata_messages, build_amem_link_messages,
    build_reasoningbank_trajectory, build_reasoningbank_messages,
)


def _prompt_excerpt(c: Dict[str, Any], n: int = 120) -> str:
    p = (c.get("prompt") or "").strip().replace("\n", " ")
    if not p:
        return ""
    return (p[:n] + "…") if len(p) > n else p


# ---------------------------
# HotpotQA hint helpers
# ---------------------------
_HOTPOT_FINAL_RE = re.compile(r"^\s*Final\s*Answer\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_HOTPOT_SF_RE = re.compile(r"^\s*Supporting\s*Facts\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)

# strict: Title[12] with fullmatch
_HOTPOT_SF_ITEM_RE = re.compile(r"\s*(.+?)\s*\[\s*(\d+)\s*\]\s*")

# tolerant: search anywhere inside the token
_HOTPOT_SF_ITEM_SEARCH_RE = re.compile(r"(.+?)\[\s*(\d+)\s*\]")

# strip one layer of wrapper around a whole list or a token
_HOTPOT_SF_WRAPPER_RE = re.compile(r"^\s*[\[\(<]\s*(.*?)\s*[\]\)>]\s*$")
_MUSIQUE_ANSWER_RE = re.compile(r"^\s*(?:Final\s*)?Answer\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _is_hotpotqa_case(c: Dict[str, Any]) -> bool:
    ds = (c.get("dataset") or "").strip().lower()
    if ds:
        return ds == "hotpotqa"
    tid = (c.get("task_id") or "")
    return tid.startswith("HotpotQA/")


def _is_musique_case(c: Dict[str, Any]) -> bool:
    ds = (c.get("dataset") or "").strip().lower()
    if ds:
        return ds == "musique"
    tid = (c.get("task_id") or "")
    return tid.startswith("MuSiQue/")


def _is_alfworld_case(c: Dict[str, Any]) -> bool:
    ds = (c.get("dataset") or "").strip().lower()
    if ds:
        return ds == "alfworld"
    tid = (c.get("task_id") or "")
    return tid.startswith("ALFWorld/")


def _alfworld_action_lines(text: str) -> List[str]:
    out: List[str] = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"^[-*]\s+", "", s)
        s = re.sub(r"^\d+[\.)]\s+", "", s)
        s = re.sub(r"^act:\s*", "", s, flags=re.IGNORECASE)
        if s.lower().startswith("cause:"):
            continue
        out.append(re.sub(r"\s+", " ", s.lower()).strip())
    return out


def _alfworld_plan_pattern(code: str) -> Tuple[str, int]:
    acts = _alfworld_action_lines(code)
    if not acts:
        return "unknown", 0

    take_idx = next((i for i, a in enumerate(acts) if a.startswith("take ")), None)
    operate_idx = next(
        (i for i, a in enumerate(acts) if re.match(r"^(clean|rinse|wash|heat|cool) ", a)),
        None,
    )
    put_idx = next((i for i, a in enumerate(acts) if a.startswith("put ") or a.startswith("place ")), None)

    if take_idx is None and put_idx is not None:
        pattern = "destination_before_take"
    elif take_idx is None:
        pattern = "search_only"
    elif operate_idx is not None and put_idx is not None:
        pattern = "search_take_operate_deliver"
    elif put_idx is None:
        pattern = "search_then_take"
    elif take_idx >= 3:
        pattern = "search_before_take_then_deliver"
    else:
        pattern = "direct_take_then_deliver"
    return pattern, len(acts)


def _alfworld_failure_pattern(
    sig: str,
    code: str = "",
    task_type: str = "",
) -> Tuple[str, str]:
    s = re.sub(r"\s+", " ", (sig or "").strip().lower())

    if "invalid_action" in s:
        return (
            "invalid_action_grammar",
            "Use only canonical ALFWorld action templates.",
        )
    if "missing_precondition" in s:
        if "open the destination container" in s:
            return (
                "missing_open_at_destination",
                "After going to a closable final destination, explicitly open that destination immediately before the put action.",
            )
        if "open the predicted container" in s:
            return (
                "missing_open_at_source",
                "After going to a closable source, explicitly open that source before examining or taking the object.",
            )
        if "predicted appliance" in s:
            return (
                "missing_go_to_appliance",
                "Immediately before clean/heat/cool, add an explicit go to the same sinkbasin/microwave/fridge named by the operation.",
            )
        if "navigate to" in s:
            return (
                "missing_go_before_interaction",
                "Visit a receptacle before examining, opening, taking from, putting into/on, or operating with it.",
            )

    # New non-oracle ALFWorld feedback intentionally contains no required_* or
    # expected_next fields.  Derive actionable patterns from the agent's own
    # trajectory and public task type instead.
    if "goal_mismatch" in s:
        plan_pattern, _ = _alfworld_plan_pattern(code)
        task_type_norm = (task_type or "").strip().lower()
        actions = _alfworld_action_lines(code)
        has_operation = any(re.match(r"^(clean|rinse|wash|heat|cool) ", a) for a in actions)
        has_put = any(a.startswith("put ") or a.startswith("place ") for a in actions)
        has_take = any(a.startswith("take ") for a in actions)
        take_count = sum(a.startswith("take ") for a in actions)
        put_count = sum(a.startswith("put ") or a.startswith("place ") for a in actions)
        has_use = any(a.startswith("use ") for a in actions)
        if not has_take:
            return (
                "missing_object_acquisition",
                "Search candidate receptacles, then include a coherent take action before later phases.",
            )
        if task_type_norm in ("clean_and_place", "heat_and_place", "cool_and_place") and not has_operation:
            return (
                "missing_task_operation",
                "After taking the object, perform the task-specific clean/heat/cool phase before delivery.",
            )
        if task_type_norm == "examine" and not has_use:
            return (
                "missing_lamp_use",
                "After taking the object, go to the lamp named in the public instruction and emit the canonical 'use <lamp>' action.",
            )
        if task_type_norm == "pick_two" and (take_count < 2 or put_count < 2):
            return (
                "incomplete_pick_two",
                "Use two explicit take actions and two corresponding put actions for the public object type; never use 'them' as an action object.",
            )
        if task_type_norm != "examine" and not has_put:
            return (
                "missing_final_delivery",
                "After acquisition and any required operation, navigate to the public destination and place the object.",
            )
        return (
            f"unresolved_{plan_pattern}",
            "Do not repeat the same source guess. Change the candidate-search order while preserving valid public goal phases.",
        )

    req_operate = re.search(r"required_operate='([^']+)'", s)
    pred_operate = re.search(r"pred_operate='([^']+)'", s)
    if req_operate and (not pred_operate or pred_operate.group(1).strip() != req_operate.group(1).strip()):
        return (
            "missing_or_wrong_operation",
            "For clean/heat/cool tasks, operate on the object after taking it and before final placement.",
        )

    req_take = re.search(r"required_take='([^']+)'", s)
    pred_take = re.search(r"pred_take='([^']+)'", s)
    if req_take:
        pred_take_text = (pred_take.group(1) if pred_take else "").strip()
        req_take_text = req_take.group(1).strip()
        if pred_take_text == "<none>":
            return (
                "missing_confirmed_take",
                "Do not move to the destination or emit a put step before the object has been found and taken.",
            )
        if pred_take_text and pred_take_text != req_take_text:
            return (
                "wrong_source_guess",
                "If the source is uncertain, search candidate receptacles first instead of taking from a guessed location.",
            )

    if "order_mismatch" in s:
        return (
            "phase_order_error",
            "Keep the trajectory in search -> take -> optional operation -> deliver order.",
        )

    return (
        "trajectory_mismatch",
        "Reuse only abstract planning patterns from memory; do not copy literal receptacles from other tasks.",
    )


def _alfworld_fix_pattern(diff: str) -> str:
    added = []
    for ln in (diff or "").splitlines():
        s = ln.strip().lower()
        if not s or s.startswith("+++") or s.startswith("---") or s.startswith("@@"):
            continue
        if s.startswith("+"):
            added.append(s[1:].strip())

    if any(re.match(r"^(clean|rinse|wash|heat|cool) ", a) for a in added):
        return "add required operation before final placement"
    if any(a.startswith("open ") for a in added):
        return "add required open before interaction"
    if any(a.startswith("examine ") for a in added):
        return "search/examine candidate receptacles before take"
    if any(a.startswith("go to ") for a in added):
        return "visit candidate receptacles before take or delivery"
    if any(a.startswith("take ") for a in added):
        return "rewrite the source-search and take steps"
    return "rewrite the search -> take -> optional operation -> deliver structure"


def _hotpot_normalize_answer(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def _hotpot_strip_wrappers(s: str) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    for _ in range(2):
        m = _HOTPOT_SF_WRAPPER_RE.match(t)
        if not m:
            break
        t = (m.group(1) or "").strip()
    return t


def _hotpot_normalize_title(s: str) -> str:
    """
    Normalize a supporting-fact title token to reduce parser/hint pollution:
      - strip outer wrappers [] <> ()
      - tolerate "Title = ..." / "title: ..."
      - strip quotes / stray brackets
      - collapse whitespace
    """
    if s is None:
        return ""
    t = _hotpot_strip_wrappers(str(s).strip())

    # tolerate "Title = XXX[0]" or "title: XXX[0]"
    if "=" in t:
        left, right = t.split("=", 1)
        if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
            t = right.strip()
    if ":" in t:
        left, right = t.split(":", 1)
        if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
            t = right.strip()

    # t = t.strip(" \t\r\n[]()<>\"'")
    # t = t.strip(" \t\r\n()<>\"'")
    # if t.startswith("["):
    #     t = t[1:].lstrip()
    # if t.endswith("]"):
    #     t = t[:-1].rstrip()
    t = t.strip(" \t\r\n\"'")

    t = re.sub(r"\s+", " ", t).strip()
    return t


def _hotpot_extract_final(text: str) -> str:
    if not text:
        return ""
    m = _HOTPOT_FINAL_RE.search(text)
    if not m:
        return ""
    return (m.group(1) or "").strip()


def _hotpot_extract_supporting_facts(text: str) -> List[Tuple[str, int]]:
    """
    Parse Supporting Facts line from model output (tolerant):
      Supporting Facts: TitleA[2], TitleB[0]
      Supporting Facts: <TitleA[2], TitleB[0]>
      Supporting Facts: [TitleA[2], TitleB[0]]
      Supporting Facts: Title = TitleA[2], TitleB[0]
    Returns list of (title, sent_id). Missing line -> [].
    """
    if not text:
        return []
    m = _HOTPOT_SF_RE.search(text)
    if not m:
        return []

    raw = (m.group(1) or "").strip()
    if not raw:
        return []

    whole = _hotpot_strip_wrappers(raw)

    tmp = whole.replace(";", ",")
    parts = [p.strip() for p in tmp.split(",") if p.strip()]

    items: List[Tuple[str, int]] = []
    for part in parts:
        token = _hotpot_strip_wrappers(part).strip()

        if "=" in token:
            left, right = token.split("=", 1)
            if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
                token = right.strip()
        if ":" in token:
            left, right = token.split(":", 1)
            if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
                token = right.strip()

        mm = _HOTPOT_SF_ITEM_RE.fullmatch(token)
        if mm:
            title = _hotpot_normalize_title(mm.group(1))
            try:
                sid = int(mm.group(2))
            except Exception:
                continue
            if title:
                items.append((title, sid))
            continue

        mm2 = _HOTPOT_SF_ITEM_SEARCH_RE.search(token)
        if mm2:
            title = _hotpot_normalize_title(mm2.group(1))
            try:
                sid = int(mm2.group(2))
            except Exception:
                continue
            if title:
                items.append((title, sid))
            continue

    return items



def _hotpot_question_type_from_prompt(prompt: str) -> str:
    """
    Use the dataset-serialized prompt:
      Question:
      ...
    Infer coarse question type.
    """
    if not prompt:
        return "unknown"

    # find next non-empty line after "Question:"
    lines = prompt.splitlines()
    q_line = ""
    for i, ln in enumerate(lines):
        if ln.strip().lower() == "question:":
            for j in range(i + 1, min(i + 8, len(lines))):
                s = lines[j].strip()
                if s:
                    q_line = s
                    break
            break
        if ln.strip().lower().startswith("question:"):
            rest = ln.split(":", 1)[1].strip()
            if rest:
                q_line = rest
                break

    s = (q_line or "").strip().lower()
    if not s:
        return "unknown"
    if s.startswith(("is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "could ", "has ", "have ", "had ")):
        return "yesno"
    if s.startswith("who"):
        return "who"
    if s.startswith("when"):
        return "when"
    if s.startswith("where"):
        return "where"
    if s.startswith("which"):
        return "which"
    if s.startswith("how many"):
        return "how_many"
    return "other"


def _hotpot_answer_type_from_final(final_norm: str) -> str:
    if final_norm in ("yes", "no"):
        return "yesno"
    return "entity"


def _hotpot_hop_pattern_from_sf(sf: List[Tuple[str, int]]) -> str:
    titles = sorted({_hotpot_normalize_title(t) for (t, _) in sf if _hotpot_normalize_title(t)})
    n = len(titles)
    if n <= 0:
        return "0-hop"
    if n == 1:
        return "1-hop"
    if n == 2:
        return "2-hop"
    return ">2-hop"


def _hotpot_sf_to_str(sf: List[Tuple[str, int]], max_items: int = 6) -> str:
    if not sf:
        return "<MISSING>"
    items = [f"{_hotpot_normalize_title(t)}[{i}]" for (t, i) in sf[:max_items] if _hotpot_normalize_title(t)]
    if len(sf) > max_items:
        items.append("…")
    return ", ".join(items) if items else "<MISSING>"


def _hotpot_titles(sf: List[Tuple[str, int]]) -> List[str]:
    return sorted({_hotpot_normalize_title(t) for (t, _) in sf if _hotpot_normalize_title(t)})


def _qa_normalize_answer(s: Any) -> str:
    if not s:
        return ""
    text = str(s).strip()
    text = re.sub(r"^\s*(return|print|echo)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[A-Za-z_]\w*\s*=\s*", "", text)
    text = text.replace('"', "").replace("'", "")
    text = text.replace("(", " ").replace(")", " ")
    text = text.replace("{", " ").replace("}", " ")
    text = text.replace("\\", "")
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _musique_extract_answer(text: str) -> str:
    if not text:
        return ""
    m = _MUSIQUE_ANSWER_RE.search(text)
    if m:
        return (m.group(1) or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _musique_answer_type(final_norm: str) -> str:
    s = (final_norm or "").strip()
    if not s:
        return "empty"
    if s in ("yes", "no"):
        return "yesno"
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", s):
        return "numeric"
    n_tokens = len(s.split())
    if n_tokens <= 3:
        return "short_entity"
    return "long_phrase"


def _sanitize_musique_signature(sig: str) -> str:
    """
    Keep MuSiQue hints pred-side only even when loading older artifacts whose
    failure_signature was built from a trace containing gold_norm/GOLD fields.
    """
    s = str(sig or "")
    s = re.sub(r"\s*\|\s*gold_norm\s*=\s*[^|]+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bGOLD\s*=\s*[^|]+", "GOLD=<HIDDEN>", s, flags=re.IGNORECASE)
    s = re.sub(r"\bgold_answer\s*=\s*[^|]+", "gold_answer=<HIDDEN>", s, flags=re.IGNORECASE)
    return s.strip()


# ---------------------------
# Core graph maps
# ---------------------------
def build_maps():
    cases = graph_store.load_cases()
    fixed_edges = graph_store.load_fixed_by_edges()
    sim_edges = graph_store.load_similar_to_edges()

    # anchor layer
    contains_edges = graph_store.load_task_contains_edges()

    case_by_id = {c["case_id"]: c for c in cases}

    # keep latest edge per src_case_id if duplicates exist
    fixed_by: Dict[str, Dict[str, Any]] = {}
    for e in fixed_edges:
        fixed_by[e["src_case_id"]] = e

    similar_adj: Dict[str, List[Tuple[str, float]]] = {}
    for e in sim_edges:
        similar_adj.setdefault(e["src_case_id"], []).append(
            (e["dst_case_id"], float(e.get("score", 0.0)))
        )
    for k in similar_adj:
        similar_adj[k].sort(key=lambda x: x[1], reverse=True)

    # task_id -> list[(case_id, created_at)] (dedup by case_id, keep latest)
    task_to_cases: Dict[str, Dict[str, int]] = {}
    for e in contains_edges:
        task_id = e["task_id"]
        cid = e["dst_case_id"]
        ts = int(e.get("created_at", 0))

        m = task_to_cases.setdefault(task_id, {})
        prev = m.get(cid)
        if prev is None or ts > prev:
            m[cid] = ts

    # convert to list sorted by created_at desc (latest first)
    task_to_case_ids: Dict[str, List[str]] = {}
    for task_id, m in task_to_cases.items():
        items = sorted(m.items(), key=lambda x: x[1], reverse=True)  # (cid, ts)
        task_to_case_ids[task_id] = [cid for cid, _ts in items]

    return case_by_id, fixed_by, similar_adj, task_to_case_ids


def get_task_anchor_cases(
    task_id: str,
    case_by_id: Dict[str, Any],
    task_to_case_ids: Dict[str, List[str]],
    max_items: int = 2,
) -> List[Dict[str, Any]]:
    out = []
    for cid in task_to_case_ids.get(task_id, [])[:max_items]:
        c = case_by_id.get(cid)
        if c is not None:
            out.append(c)
    return out


def dedup_cases(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for c in cases:
        cid = c.get("case_id")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(c)
    return out


def expand_similar_cases(
    seed_case_ids: List[str],
    case_by_id: Dict[str, Any],
    similar_adj: Dict[str, List[Tuple[str, float]]],
    hop1_k: int = 5,
    max_total: int = 20,
) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []

    def add(cid: str):
        if cid in case_by_id and cid not in seen:
            seen.add(cid)
            out.append(case_by_id[cid])

    # include seeds themselves first
    for cid in seed_case_ids:
        add(cid)

    # 1-hop expansion on similar_to
    for cid in seed_case_ids:
        for nb, _s in similar_adj.get(cid, [])[:hop1_k]:
            add(nb)
            if len(out) >= max_total:
                break
        if len(out) >= max_total:
            break

    return out


def expand_fixed_by_cases(
    sim_cases: List[Dict[str, Any]],
    case_by_id: Dict[str, Any],
    fixed_by: Dict[str, Dict[str, Any]],
    max_total: int = 10,
) -> List[Dict[str, Any]]:
    """
    C_fix = expand_fixed_by(C_sim):
      for each case in C_sim, if it has an outgoing fixed_by edge, include the dst_case.
    """
    out: List[Dict[str, Any]] = []
    seen = set()

    for c in sim_cases:
        src = c.get("case_id")
        if not src:
            continue

        e = fixed_by.get(src)
        if not e:
            continue

        dst = e.get("dst_case_id")
        if not dst:
            continue

        if dst in seen:
            continue

        cc = case_by_id.get(dst)
        if cc is None:
            continue

        seen.add(dst)
        out.append(cc)

        if len(out) >= max_total:
            break

    return out


def build_candidates_with_anchor(
    task_id: str,
    seed_case_ids_q: List[str],
    seed_case_ids_task: List[str],
    case_by_id: Dict[str, Any],
    fixed_by: Dict[str, Dict[str, Any]],
    similar_adj: Dict[str, List[Tuple[str, float]]],
    task_to_case_ids: Dict[str, List[str]],
    anchor_max_cases: int = 2,
    sim_hop1_k: int = 5,
    sim_max_total: int = 20,
    fix_max_total: int = 10,
    cap_total: int = 30,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Implements the 3-path candidate structure:

      C_task = anchor_cases
      C_sim  = expand_similar(seeds_from(Case_q) ∪ seeds_from(C_task))
      C_fix  = expand_fixed_by(C_sim)
      C      = dedup(C_task ∪ C_sim ∪ C_fix), then cap

    Returns: (C_task, C_sim, C_fix, C_final)
    """
    C_task = get_task_anchor_cases(
        task_id=task_id,
        case_by_id=case_by_id,
        task_to_case_ids=task_to_case_ids,
        max_items=anchor_max_cases,
    )

    seed_ids = []
    seen_seed = set()
    for cid in (seed_case_ids_q + seed_case_ids_task):
        if cid and cid not in seen_seed:
            seen_seed.add(cid)
            seed_ids.append(cid)

    C_sim = expand_similar_cases(
        seed_case_ids=seed_ids,
        case_by_id=case_by_id,
        similar_adj=similar_adj,
        hop1_k=sim_hop1_k,
        max_total=sim_max_total,
    )

    C_fix = expand_fixed_by_cases(
        sim_cases=C_sim,
        case_by_id=case_by_id,
        fixed_by=fixed_by,
        max_total=fix_max_total,
    )

    C_final = dedup_cases(C_task + C_sim + C_fix)
    if cap_total and len(C_final) > cap_total:
        C_final = C_final[:cap_total]

    return C_task, C_sim, C_fix, C_final


def make_similar_only_hint(sim_cases: List[Dict[str, Any]], max_items: int = 5) -> str:
    items = []
    for c in sim_cases[:max_items]:
        if c.get("zone") == "warning":
            items.append(f"- warning: failure_type={c.get('failure_type')}")
        else:
            items.append(f"- golden: task_id={c.get('task_id')}")
    if not items:
        return ""
    return "Relevant past cases:\n" + "\n".join(items)


def make_warning_only_hint(cases: List[Dict[str, Any]], max_items: int = 5) -> str:
    """
    Multi-item warning hint:
      - golden: include example code (same as similar-only)
      - warning: include failure_signature (more than similar-only)
    """
    items: List[str] = []
    for c in cases[:max_items]:
        if c.get("zone") == "warning":
            items.append(f"- warning: failure_signature={c.get('failure_signature','')}")
        else:
            items.append(f"- golden: task_id={c.get('task_id')}")
    if not items:
        return ""
    return (
        "Relevant past cases:\n"
        + "\n".join(items)
        + "\n\n"
        + "Try to avoid repeating warning patterns."
    )


def make_fixed_by_hint(
    cases: List[Dict[str, Any]],
    fixed_by: Dict[str, Dict[str, Any]],
    max_items: int = 5,
    max_diff_lines: int = 80,
) -> str:
    """
    Multi-item fix hint:
      - for code datasets: keep original behavior
      - for hotpotqa: include question type, supporting facts, normalized final answer; and for warning+fix include before/after + patch
      - for musique: include question excerpts and reasoning diffs
      - for alfworld: include action-trajectory failure/fix patterns without copying task-specific receptacles
    """
    items: List[str] = []

    def _truncate_diff(diff: str) -> str:
        # A zero budget is an explicit request to suppress raw trajectory/code
        # diffs while retaining the higher-level failure and fix patterns.
        # This is useful for ALFWorld, where long literal action diffs can both
        # inflate the prompt and encourage copying task-specific receptacles.
        if max_diff_lines <= 0:
            return ""
        lines = (diff or "").splitlines()
        if len(lines) > max_diff_lines:
            lines = lines[:max_diff_lines] + ["... <TRUNCATED>"]
        return "\n".join(lines)

    for c in cases[:max_items]:
        is_hotpot = _is_hotpotqa_case(c)
        is_musique = _is_musique_case(c)
        is_alfworld = _is_alfworld_case(c)

        if c.get("zone") == "warning":
            cid = c.get("case_id", "")
            sig = c.get("failure_signature", "") or ""
            e = fixed_by.get(cid)

            # -------- HotpotQA warning (+ optional fix) --------
            if is_hotpot:
                task_id = c.get("task_id", "")
                prompt = (c.get("prompt") or "")
                qtype = _hotpot_question_type_from_prompt(prompt)
                pred_final = _hotpot_normalize_answer(_hotpot_extract_final(c.get("code", "")))
                pred_sf = _hotpot_extract_supporting_facts(c.get("code", ""))
                ans_type = _hotpot_answer_type_from_final(pred_final)
                hop = _hotpot_hop_pattern_from_sf(pred_sf)

                before_titles = _hotpot_titles(pred_sf)

                if e and e.get("diff"):
                    diff_text = _truncate_diff(e.get("diff", ""))

                    items.append(
                        "- warning+fix (hotpotqa):\n"
                        f"  task_id: {task_id}\n"
                        f"  question_type: {qtype}\n"
                        f"  before: ans_type={ans_type}, hop={hop}, support_titles={before_titles}\n"
                        f"  before_support_facts: {_hotpot_sf_to_str(pred_sf)}\n"
                        "  patch (reasoning_fix):\n"
                        f"{diff_text}"
                    )
                else:
                    items.append(
                        "- warning (hotpotqa):\n"
                        f"  task_id: {task_id}\n"
                        f"  question_type: {qtype}\n"
                        f"  failure_signature: {sig}\n"
                        f"  pred_final_norm: {pred_final or '<EMPTY>'}\n"
                        f"  pred_support_facts: {_hotpot_sf_to_str(pred_sf)}\n"
                        f"  pred_support_titles: {before_titles}\n"
                        f"  ans_type={ans_type}, hop={hop}"
                    )
                continue

            # -------- MuSiQue warning (+ optional fix) --------
            if is_musique:
                task_id = c.get("task_id", "")
                sig_show = _sanitize_musique_signature(sig)
                prompt = (c.get("prompt") or "")
                qtype = _hotpot_question_type_from_prompt(prompt)
                pred_final = _qa_normalize_answer(_musique_extract_answer(c.get("code", "")))
                ans_type = _musique_answer_type(pred_final)
                if e and e.get("diff"):
                    diff_text = _truncate_diff(e.get("diff", ""))
                    items.append(
                        "- warning+fix (musique):\n"
                        f"  task_id: {task_id}\n"
                        f"  question_type: {qtype}\n"
                        f"  before: ans_type={ans_type}, pred_final_norm={pred_final or '<EMPTY>'}\n"
                        f"  failure_signature: {sig_show}\n"
                        "  patch (reasoning_fix):\n"
                        + f"{diff_text}"
                    )
                else:
                    items.append(
                        "- warning (musique):\n"
                        f"  task_id: {task_id}\n"
                        f"  question_type: {qtype}\n"
                        f"  failure_signature: {sig_show}\n"
                        f"  pred_final_norm: {pred_final or '<EMPTY>'}\n"
                        f"  ans_type={ans_type}"
                    )
                continue

            # -------- ALFWorld warning (+ optional fix) --------
            if is_alfworld:
                task_id = c.get("task_id", "")
                task_type = (c.get("task_type") or "").strip().lower()
                pattern, lesson = _alfworld_failure_pattern(
                    sig,
                    code=c.get("code", "") or "",
                    task_type=task_type,
                )
                if e and e.get("diff"):
                    diff_text = _truncate_diff(e.get("diff", ""))
                    # Derive the abstract repair from the full stored diff even
                    # when the literal diff is intentionally hidden.
                    fix_pattern = _alfworld_fix_pattern(e.get("diff", ""))
                    item = (
                        "- warning+fix (alfworld):\n"
                        f"  task_id: {task_id}\n"
                        + (f"  task_type: {task_type}\n" if task_type else "")
                        + f"  failure_pattern: {pattern}\n"
                        + f"  lesson: {lesson}\n"
                        + f"  fix_pattern: {fix_pattern}"
                    )
                    if diff_text:
                        item += "\n  action_diff (warning_to_success):\n" + diff_text
                    items.append(item)
                else:
                    items.append(
                        "- warning (alfworld):\n"
                        f"  task_id: {task_id}\n"
                        + (f"  task_type: {task_type}\n" if task_type else "")
                        + f"  failure_pattern: {pattern}\n"
                        + f"  lesson: {lesson}"
                    )
                continue

            # -------- Original code-dataset warning (+ optional fix) --------
            if e and e.get("diff"):
                diff_show = _truncate_diff(e.get("diff", ""))
                items.append(
                    "- warning+fix:\n"
                    f"  failure_signature: {sig}\n"
                    "  fix_patch (unified diff):\n"
                    f"{diff_show}"
                )
            else:
                items.append(f"- warning: failure_signature={sig}")

        else:
            # -------- golden --------
            if _is_hotpotqa_case(c):
                task_id = c.get("task_id", "")
                prompt = (c.get("prompt") or "")
                qtype = _hotpot_question_type_from_prompt(prompt)

                final_norm = _hotpot_normalize_answer(_hotpot_extract_final(c.get("code", "")))
                sf = _hotpot_extract_supporting_facts(c.get("code", ""))
                ans_type = _hotpot_answer_type_from_final(final_norm)
                hop = _hotpot_hop_pattern_from_sf(sf)

                items.append(
                    "- golden (hotpotqa):\n"
                    f"  task_id: {task_id}\n"
                    f"  question_type: {qtype}\n"
                    f"  final_answer_norm: {final_norm or '<EMPTY>'}\n"
                    f"  supporting_facts: {_hotpot_sf_to_str(sf)}\n"
                    f"  support_titles: {_hotpot_titles(sf)}\n"
                    f"  ans_type={ans_type}, hop={hop}"
                )
                continue

            if _is_musique_case(c):
                task_id = c.get("task_id", "")
                prompt = (c.get("prompt") or "")
                qtype = _hotpot_question_type_from_prompt(prompt)
                final_norm = _qa_normalize_answer(_musique_extract_answer(c.get("code", "")))
                ans_type = _musique_answer_type(final_norm)
                items.append(
                    "- golden (musique):\n"
                    f"  task_id: {task_id}\n"
                    f"  question_type: {qtype}\n"
                    f"  final_answer_norm: {final_norm or '<EMPTY>'}\n"
                    f"  ans_type={ans_type}"
                )
                continue

            if _is_alfworld_case(c):
                task_id = c.get("task_id", "")
                task_type = (c.get("task_type") or "").strip().lower()
                pattern, n_steps = _alfworld_plan_pattern(c.get("code", "") or "")
                items.append(
                    "- golden (alfworld):\n"
                    f"  task_id: {task_id}\n"
                    + (f"  task_type: {task_type}\n" if task_type else "")
                    + f"  plan_pattern: {pattern}\n"
                    + f"  trajectory_steps: {n_steps}\n"
                    + "  note: reuse the phase pattern only; do not copy literal receptacles."
                )
                continue

            items.append(f"- golden: task_id={c.get('task_id')}")

    if not items:
        return ""
    return (
        "Relevant past cases:\n"
        + "\n".join(items)
        + "\n\n"
        + "Apply relevant fix ideas if a fix delta/patch is provided."
    )


# Online memory retrieval and incremental updates

class OnlineAMemState:
    """
    Adapted A-MEM baseline:
      - stores each task attempt as an atomic note
      - uses the same embedding model and TOPK/HINT_MAX_ITEMS as EXG
      - builds LLM-generated note metadata and semantic links
      - does not use EXG fixed_by/warning/golden typed graph relations
    """

    def __init__(self):
        self.note_by_id: Dict[str, Dict[str, Any]] = {}
        self.links: Dict[str, List[str]] = {}
        self.faiss = FaissIndex()
        self.retrieve_k = int(getattr(config, "TOPK", 10))
        self.hint_max_items = int(getattr(config, "HINT_MAX_ITEMS", 5))
        self.n_notes = 0
        self.n_links = 0
        self.n_evolved_neighbors = 0

    def _note_search_text(self, note: Dict[str, Any]) -> str:
        keywords = ", ".join([str(x) for x in note.get("keywords", [])])
        tags = ", ".join([str(x) for x in note.get("tags", [])])
        return "\n".join([
            f"content: {note.get('content', '')}",
            f"context: {note.get('context', '')}",
            f"keywords: {keywords}",
            f"tags: {tags}",
        ])

    def _rebuild_faiss(self) -> None:
        self.faiss.index.reset()
        self.faiss.case_ids = []
        self.faiss.texts = []
        cases = [
            {"case_id": nid, "text": self._note_search_text(note)}
            for nid, note in self.note_by_id.items()
        ]
        if cases:
            self.faiss.add_cases(cases, text_fn=lambda c: c["text"])

    def _note_text_from_case(self, case: Dict[str, Any]) -> str:
        outcome = "success" if case.get("zone") == "golden" else "failure"
        parts = [
            f"task_id: {case.get('task_id', '')}",
            f"attempt_id: {case.get('attempt_id', '')}",
            f"outcome: {outcome}",
            f"failure_type: {case.get('failure_type', '')}",
        ]
        sig = (case.get("failure_signature") or "").strip()
        if sig:
            parts.append(f"failure_signature: {_clip_text(sig, 600)}")
        prompt = (case.get("prompt") or "").strip()
        if prompt:
            parts.append(f"task_prompt_excerpt: {_clip_text(prompt, 900)}")
        output = (case.get("code") or "").strip()
        if output:
            parts.append(f"agent_output_excerpt: {_clip_text(output, 1200)}")
        return "\n".join(parts)



    def _analyze_content(self, content: str) -> Tuple[Dict[str, Any], Dict[str, int], float]:
        t0 = time.perf_counter()
        text, usage, _raw = chat_completion(build_amem_metadata_messages(content))
        ms = (time.perf_counter() - t0) * 1000.0
        obj = _parse_json_obj(text)
        keywords = obj.get("keywords", [])
        tags = obj.get("tags", [])
        if not isinstance(keywords, list):
            keywords = []
        if not isinstance(tags, list):
            tags = []
        context = obj.get("context", "")
        if not isinstance(context, str):
            context = ""
        return {"keywords": keywords[:10], "context": context, "tags": tags[:10]}, usage, ms

    def _link_and_evolve(self, note: Dict[str, Any]) -> Tuple[List[str], Dict[str, int], float, List[Dict[str, Any]]]:
        if not self.note_by_id:
            return [], _empty_usage(), 0.0, []

        nn = self.faiss.search(note["content"], k=min(self.retrieve_k, len(self.note_by_id)))
        neighbor_notes = [self.note_by_id[nid] for nid, _ in nn if nid in self.note_by_id]
        if not neighbor_notes:
            return [], _empty_usage(), 0.0, []

        t0 = time.perf_counter()
        text, usage, _raw = chat_completion(build_amem_link_messages(note, neighbor_notes))
        ms = (time.perf_counter() - t0) * 1000.0
        obj = _parse_json_obj(text)

        allowed = {n["note_id"] for n in neighbor_notes}
        links = []
        for raw_nid in obj.get("suggested_connections", []) or []:
            nid = str(raw_nid)
            if nid not in allowed and nid.isdigit():
                idx = int(nid)
                if 0 <= idx < len(neighbor_notes):
                    nid = neighbor_notes[idx]["note_id"]
            if nid in allowed and nid not in links:
                links.append(nid)

        if isinstance(obj.get("context"), str) and obj["context"].strip():
            note["context"] = obj["context"].strip()
        if isinstance(obj.get("tags"), list):
            note["tags"] = [str(x) for x in obj["tags"][:10]]

        evolved_neighbors = 0
        evolved_notes: List[Dict[str, Any]] = []
        contexts = obj.get("new_context_neighborhood", [])
        tags_list = obj.get("new_tags_neighborhood", [])
        if not isinstance(contexts, list):
            contexts = []
        if not isinstance(tags_list, list):
            tags_list = []
        for i, neighbor in enumerate(neighbor_notes):
            changed = False
            if i < len(contexts) and isinstance(contexts[i], str) and contexts[i].strip():
                new_context = contexts[i].strip()
                if new_context != neighbor.get("context", ""):
                    neighbor["context"] = new_context
                    changed = True
            if i < len(tags_list) and isinstance(tags_list[i], list):
                new_tags = [str(x) for x in tags_list[i][:10]]
                if new_tags != neighbor.get("tags", []):
                    neighbor["tags"] = new_tags
                    changed = True
            if changed:
                evolved_neighbors += 1
                evolved_notes.append(dict(neighbor))
        self.n_evolved_neighbors += evolved_neighbors

        return links[: self.retrieve_k], usage, ms, evolved_notes

    def retrieve_hint_for_attempt(self, prompt_text: str) -> Tuple[str, float, Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()
        if not self.note_by_id:
            return "", (time.perf_counter() - t0) * 1000.0, {"n_hint_notes": 0, "hint_note_ids": []}, self.stats()

        nn = self.faiss.search(prompt_text, k=min(self.retrieve_k, len(self.note_by_id)))
        seed_ids = [nid for nid, _ in nn if nid in self.note_by_id]

        ordered_ids: List[str] = []
        linked_ids: List[str] = []
        for nid in seed_ids:
            if nid not in ordered_ids:
                ordered_ids.append(nid)
            for linked in self.links.get(nid, []):
                if linked in self.note_by_id and linked not in ordered_ids:
                    ordered_ids.append(linked)
                    linked_ids.append(linked)
            if len(ordered_ids) >= self.hint_max_items:
                break

        ordered_ids = ordered_ids[: self.hint_max_items]
        lines = []
        for nid in ordered_ids:
            note = self.note_by_id[nid]
            lines.append(
                "- note_id={nid}; task_id={task_id}; outcome={outcome}; context={context}; keywords={keywords}\n"
                "  memory: {content}".format(
                    nid=nid,
                    task_id=note.get("task_id", ""),
                    outcome=note.get("outcome", ""),
                    context=_clip_text(note.get("context", ""), 220),
                    keywords=note.get("keywords", []),
                    content=_clip_text(note.get("content", ""), 900),
                )
            )

        hint = ""
        if lines:
            hint = (
                "A-MEM retrieved task-solving memories (semantic notes and links; use if helpful):\n"
                + "\n".join(lines)
            )

        debug = {
            "n_seed_notes": len(seed_ids),
            "n_hint_notes": len(ordered_ids),
            "seed_note_ids": seed_ids,
            "linked_note_ids": linked_ids,
            "hint_note_ids": ordered_ids,
        }
        return hint, (time.perf_counter() - t0) * 1000.0, debug, self.stats()

    def update_after_attempt(self, task_id: str, prompt_text: str, trial: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        trial_for_case = dict(trial)
        trial_for_case["prompt"] = prompt_text
        case = make_case(trial_for_case)
        case["prompt"] = prompt_text
        case["task_id"] = task_id
        if (trial.get("dataset") or "").strip():
            case["dataset"] = (trial.get("dataset") or "").strip().lower()

        note_id = "amem_" + case["case_id"]
        content = self._note_text_from_case(case)

        total_usage = _empty_usage()
        llm_calls = 0

        metadata, usage, meta_ms = self._analyze_content(content)
        _add_usage(total_usage, usage)
        llm_calls += 1

        note = {
            "note_id": note_id,
            "task_id": task_id,
            "attempt_id": case.get("attempt_id"),
            "outcome": "success" if case.get("zone") == "golden" else "failure",
            "content": content,
            "keywords": metadata.get("keywords", []),
            "context": metadata.get("context", ""),
            "tags": metadata.get("tags", []),
            "created_at": case.get("created_at"),
        }

        link_ids, link_usage, link_ms, evolved_notes = self._link_and_evolve(note)
        if link_ms > 0:
            llm_calls += 1
        _add_usage(total_usage, link_usage)

        note["links"] = link_ids
        self.note_by_id[note_id] = note
        self.links[note_id] = link_ids
        self.n_notes += 1
        self.n_links += len(link_ids)

        self._rebuild_faiss()

        return {
            "new_note_id": note_id,
            "link_note_ids": link_ids,
            "note": dict(note),
            "evolved_notes": evolved_notes,
            "llm_calls": llm_calls,
            "usage": total_usage,
            "memory_ms": (time.perf_counter() - t0) * 1000.0,
            "metadata_ms": meta_ms,
            "link_ms": link_ms,
            "stats": self.stats(),
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "n_notes": self.n_notes,
            "n_links": self.n_links,
            "n_evolved_neighbors": self.n_evolved_neighbors,
        }

class OnlineReasoningBankState:
    """
    ReasoningBank baseline:
      - stores each completed attempt as one experience entry
      - extracts up to 3 structured reasoning memory items from success/failure
      - retrieves prior entries with EXG's embedding model and TOPK
      - injects at most HINT_MAX_ITEMS memory items
      - uses simple append-only consolidation, matching the paper's minimal design
    """

    def __init__(self):
        self.entry_by_id: Dict[str, Dict[str, Any]] = {}
        self.faiss = FaissIndex()
        self.retrieve_k = int(getattr(config, "TOPK", 10))
        self.hint_max_items = int(getattr(config, "HINT_MAX_ITEMS", 5))
        self.max_items_per_attempt = int(os.getenv("REASONINGBANK_MAX_ITEMS_PER_ATTEMPT", "3"))
        self.n_entries = 0
        self.n_items = 0

    def _entry_search_text(self, entry: Dict[str, Any]) -> str:
        # The released ReasoningBank code indexes prior task queries. We keep
        # that behavior and let the retrieved entry contribute all its items.
        return entry.get("query", "") or ""

    def retrieve_hint_for_attempt(self, prompt_text: str) -> Tuple[str, float, Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()
        if not self.entry_by_id:
            return "", (time.perf_counter() - t0) * 1000.0, {"n_hint_entries": 0, "n_hint_items": 0}, self.stats()

        nn = self.faiss.search(prompt_text, k=min(self.retrieve_k, len(self.entry_by_id)))
        entry_ids = [eid for eid, _ in nn if eid in self.entry_by_id]

        item_lines: List[str] = []
        shown_entries: List[str] = []
        for eid in entry_ids:
            entry = self.entry_by_id[eid]
            added_from_entry = 0
            for item in entry.get("memory_items", []) or []:
                if len(item_lines) >= self.hint_max_items:
                    break
                item_lines.append(
                    "- entry_id={eid}; task_id={task_id}; outcome={outcome}\n{item}".format(
                        eid=eid,
                        task_id=entry.get("task_id", ""),
                        outcome=entry.get("outcome", ""),
                        item=_clip_text(str(item), 1200),
                    )
                )
                added_from_entry += 1
            if added_from_entry:
                shown_entries.append(eid)
            if len(item_lines) >= self.hint_max_items:
                break

        hint = ""
        if item_lines:
            hint = (
                "ReasoningBank retrieved reasoning memories (use if relevant; each item is distilled "
                "from a prior success or failure):\n" + "\n\n".join(item_lines)
            )

        debug = {
            "n_retrieved_entries": len(entry_ids),
            "n_hint_entries": len(shown_entries),
            "n_hint_items": len(item_lines),
            "retrieved_entry_ids": entry_ids,
            "hint_entry_ids": shown_entries,
        }
        return hint, (time.perf_counter() - t0) * 1000.0, debug, self.stats()


    def update_after_attempt(self, task_id: str, prompt_text: str, trial: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        trial_for_case = dict(trial)
        trial_for_case["prompt"] = prompt_text
        case = make_case(trial_for_case)
        outcome = "success" if case.get("zone") == "golden" else "failure"
        fb = (trial.get("feedback") or {}) if isinstance(trial.get("feedback"), dict) else {}
        trajectory = build_reasoningbank_trajectory(prompt_text, trial.get("code", "") or "", fb, outcome)

        messages = build_reasoningbank_messages(trajectory, outcome)

        text, usage, _raw = chat_completion(messages)
        items = _parse_reasoningbank_items(text, max_items=self.max_items_per_attempt)

        entry_id = "reasoningbank_" + case["case_id"]
        entry = {
            "entry_id": entry_id,
            "task_id": task_id,
            "attempt_id": case.get("attempt_id"),
            "outcome": outcome,
            "query": _clip_text(prompt_text, 2400),
            "trajectory": trajectory,
            "memory_items": items,
            "created_at": case.get("created_at"),
        }
        self.entry_by_id[entry_id] = entry
        self.faiss.add_cases([{"case_id": entry_id, "text": self._entry_search_text(entry)}], text_fn=lambda c: c["text"])
        self.n_entries += 1
        self.n_items += len(items)

        return {
            "new_entry_id": entry_id,
            "n_new_items": len(items),
            "memory_items": items,
            "llm_calls": 1,
            "usage": usage,
            "memory_ms": (time.perf_counter() - t0) * 1000.0,
            "stats": self.stats(),
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "n_entries": self.n_entries,
            "n_items": self.n_items,
        }

class OnlineFlatCaseMemoryState:
    """
    Stores the same case objects as EXG but removes all graph structure:
      - no task anchors / contains edges
      - no similar_to edges
      - no fixed_by relation or relational traversal
      - ranks all stored cases by content similarity and injects top-k cases
    """

    def __init__(self):
        self.case_by_id: Dict[str, Dict[str, Any]] = {}

        self.retrieve_k = int(getattr(config, "TOPK", 10))
        self.hint_max_items = int(getattr(config, "HINT_MAX_ITEMS", 5))
        self.fix_max_diff_lines = int(getattr(config, "FIX_MAX_DIFF_LINES", 80))
        self.sim_alpha = float(os.getenv("SIM_ALPHA", str(getattr(config, "SIM_ALPHA", 0.8))))

        self.sim_model = load_embedding_model()

        self._case_ids: List[str] = []
        self._prompt_vecs: Optional[np.ndarray] = None
        self._failure_vecs: Optional[np.ndarray] = None
        self._has_failure: Optional[np.ndarray] = None

        self.n_cases = 0
        self.n_golden_cases = 0
        self.n_warning_cases = 0

    def _embed_one(self, text: str) -> np.ndarray:
        v = self.sim_model.encode([text or " "], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)[0]

    def _get_prompt_text(self, case: Dict[str, Any]) -> str:
        return _case_text_from_case(case) or " "

    def _get_failure_text(self, case: Dict[str, Any]) -> str:
        sig = (case.get("failure_signature") or "").strip()
        return sig if sig else " "

    def _has_failure_signature(self, case: Dict[str, Any]) -> float:
        return 1.0 if (case.get("failure_signature") or "").strip() else 0.0

    def add_case_online(self, case: Dict[str, Any]) -> None:
        cid = case.get("case_id", "")
        if not cid or cid in self.case_by_id:
            return

        self.case_by_id[cid] = case
        self._case_ids.append(cid)

        prompt_vec = self._embed_one(self._get_prompt_text(case)).reshape(1, -1)
        failure_vec = self._embed_one(self._get_failure_text(case)).reshape(1, -1)
        has_failure = np.asarray([self._has_failure_signature(case)], dtype=np.float32)

        if self._prompt_vecs is None:
            self._prompt_vecs = prompt_vec
            self._failure_vecs = failure_vec
            self._has_failure = has_failure
        else:
            self._prompt_vecs = np.vstack([self._prompt_vecs, prompt_vec])
            assert self._failure_vecs is not None and self._has_failure is not None
            self._failure_vecs = np.vstack([self._failure_vecs, failure_vec])
            self._has_failure = np.concatenate([self._has_failure, has_failure], axis=0)

        self.n_cases += 1
        if case.get("zone") == "golden":
            self.n_golden_cases += 1
        elif case.get("zone") == "warning":
            self.n_warning_cases += 1

    def _candidate_indices(self, task_type: str = "") -> List[int]:
        if config.DATASET == "alfworld":
            task_type_norm = str(task_type or "").strip().lower()
            if task_type_norm:
                typed = [
                    i
                    for i, cid in enumerate(self._case_ids)
                    if str(self.case_by_id.get(cid, {}).get("task_type") or "").strip().lower() == task_type_norm
                ]
                if typed:
                    return typed
        return list(range(len(self._case_ids)))

    def retrieve_hint_for_attempt(
        self,
        prompt_text: str,
        task_type: str = "",
        failure_signature: str = "",
    ) -> Tuple[str, float, Dict[str, Any], Dict[str, Any]]:
        t0 = time.perf_counter()
        stats = self.stats()
        if not self._case_ids or self._prompt_vecs is None:
            t1 = time.perf_counter()
            return "", (t1 - t0) * 1000.0, {
                "n_scored_cases": 0,
                "n_seed_cases": 0,
                "n_hint_cases": 0,
                "hint_case_ids": [],
                "uses_failure_similarity": False,
                "uses_graph_edges": False,
                "uses_task_anchors": False,
                "uses_fixed_by": False,
            }, stats

        q_prompt = self._embed_one(prompt_text or " ")
        prompt_scores = self._prompt_vecs @ q_prompt
        scores = prompt_scores.astype(np.float32, copy=True)

        failure_query = str(failure_signature or "").strip()
        uses_failure_similarity = False
        if failure_query and self._failure_vecs is not None and self._has_failure is not None:
            q_failure = self._embed_one(failure_query)
            failure_scores = (self._failure_vecs @ q_failure) * self._has_failure
            scores = (self.sim_alpha * prompt_scores) + ((1.0 - self.sim_alpha) * failure_scores)
            uses_failure_similarity = True

        candidate_indices = self._candidate_indices(task_type=task_type)
        if not candidate_indices:
            t1 = time.perf_counter()
            return "", (t1 - t0) * 1000.0, {
                "n_scored_cases": 0,
                "n_seed_cases": 0,
                "n_hint_cases": 0,
                "hint_case_ids": [],
                "uses_failure_similarity": False,
                "uses_graph_edges": False,
                "uses_task_anchors": False,
                "uses_fixed_by": False,
            }, stats

        k = min(self.retrieve_k, len(candidate_indices))
        cand_idx = np.asarray(candidate_indices, dtype=np.int64)
        order = cand_idx[np.argsort(-scores[cand_idx])[:k]]
        top_ids = [self._case_ids[int(i)] for i in order]
        shown_cases = [
            self.case_by_id[cid]
            for cid in top_ids[: self.hint_max_items]
            if cid in self.case_by_id
        ]

        # fixed_by is an edge relation; pass an empty map so the formatter can
        # reuse warning/golden case formatting without injecting warning+fix.
        memory_hint = make_fixed_by_hint(
            shown_cases,
            fixed_by={},
            max_items=self.hint_max_items,
            max_diff_lines=self.fix_max_diff_lines,
        )

        t1 = time.perf_counter()
        debug = {
            "n_scored_cases": len(candidate_indices),
            "n_seed_cases": len(top_ids),
            "n_hint_cases": len(shown_cases),
            "seed_case_ids": top_ids,
            "hint_case_ids": [c.get("case_id") for c in shown_cases if c.get("case_id")],
            "task_type": str(task_type or "").strip().lower(),
            "uses_failure_similarity": uses_failure_similarity,
            "uses_graph_edges": False,
            "uses_task_anchors": False,
            "uses_fixed_by": False,
        }
        return memory_hint, (t1 - t0) * 1000.0, debug, self.stats()

    def stats(self) -> Dict[str, Any]:
        return {
            "n_cases": self.n_cases,
            "n_golden_cases": self.n_golden_cases,
            "n_warning_cases": self.n_warning_cases,
            "n_graph_edges": 0,
            "n_fixed_by_edges": 0,
        }

    def update_after_attempt(self, task_id: str, prompt_text: str, trial: Dict[str, Any]) -> Dict[str, Any]:
        # Keep the case schema identical to EXG before removing graph
        # structure.  Flat memory still stores only case objects.
        trial_for_case = dict(trial)
        trial_for_case["prompt"] = prompt_text
        c = make_case(trial_for_case)
        c["prompt"] = prompt_text
        c["task_id"] = task_id
        if (trial.get("dataset") or "").strip():
            c["dataset"] = (trial.get("dataset") or "").strip().lower()

        self.add_case_online(c)
        return {
            "new_case_id": c["case_id"],
            "zone": c.get("zone"),
            "failure_signature": c.get("failure_signature", "") or "",
            "stats": self.stats(),
        }
