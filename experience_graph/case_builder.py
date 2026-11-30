# case_builder.py
from typing import Dict, Any, Optional, List, Tuple
import re
import difflib
import hashlib
import ast


# ===========================
# Trace normalization (code datasets)
# ===========================
def normalize_trace(trace: str) -> str:
    """
    Normalize traceback to make failure signatures stable:
      - normalize File paths + line numbers
      - normalize addresses
      - normalize numeric literals (including floats)
      - normalize quoted strings, but do NOT destroy File "<FILE>" marker

    NOTE: This is also why you sometimes see "<NUM>" in traces/signatures:
      - it normalizes any numeric literal to "<NUM>".
    """
    t = trace or ""

    # 1) Normalize traceback file/line markers first
    t = re.sub(r'File ".*?", line \d+', 'File "<FILE>", line <N>', t)
    t = re.sub(r'line \d+', 'line <N>', t)
    t = re.sub(r'0x[0-9a-fA-F]+', '0x<ADDR>', t)

    # 2) Normalize numbers (ints and floats)
    t = re.sub(r'\b\d+(\.\d+)?\b', "<NUM>", t)

    # 3) Protect File "<FILE>" from the generic quoted-string normalization
    t = t.replace('File "<FILE>"', "File <FILE>")

    # Normalize quoted strings
    t = re.sub(r'".*?"', '"<STR>"', t)
    t = re.sub(r"'.*?'", "'<STR>'", t)

    # Restore protected token
    t = t.replace("File <FILE>", 'File "<FILE>"')

    return t.strip()


# ===========================
# Small normalizers (shared)
# ===========================
_SUPPORT_WRAPPER_RE = re.compile(r"^\s*[\[\(<]\s*(.*?)\s*[\]\)>]\s*$")

def _normalize_support_title(t: str) -> str:
    """
    Normalize supporting-fact titles before writing to case/trials.

    IMPORTANT:
      - Do NOT strip parentheses: they are part of many valid HotpotQA titles, e.g. "(film)".
      - Do NOT strip single '[' or ']' characters.
      - Only unwrap one outer wrapper layer if the WHOLE string is wrapped ([], <>, ()).
    """
    if t is None:
        return ""
    s = str(t).strip()

    # unwrap at most 2 wrapper layers, but ONLY if they wrap the whole string
    for _ in range(2):
        m = _SUPPORT_WRAPPER_RE.match(s)
        if not m:
            break
        s = (m.group(1) or "").strip()

    # remove quotes only (keep parentheses)
    s = s.strip(" \t\r\n\"'")

    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ===========================
# Failure signature
# ===========================


# ---------- HotpotQA signature helpers ----------
_HOTPOT_TRACE_PRED_ANS_RE = re.compile(r"\bpred_answer_norm=([^|]+)")
_HOTPOT_TRACE_PRED_TITLES_RE = re.compile(r"\bpred_support_titles=(\[[^\]]*\])")
_HOTPOT_TRACE_SF_MISSING_RE = re.compile(r"\bsupporting_facts_line=missing\b")
_MUSIQUE_TRACE_PRED_RE = re.compile(r"\bpred_norm=([^|]+)")


def _infer_question_pattern_from_prompt(prompt: str) -> str:
    """
    Extract question line from the dataset-serialized prompt and infer coarse type.
    Expected prompt contains:
      Question:
      ...
    """
    p = prompt or ""
    m = re.search(r"(?im)^\s*Question\s*:\s*\n(.*)$", p)
    # if the question is on the next line, handle multi-line by taking the first non-empty line after "Question:"
    if not m:
        # fallback: find "Question:" line then next non-empty line
        lines = p.splitlines()
        for i, ln in enumerate(lines):
            if ln.strip().lower() == "question:":
                for j in range(i + 1, min(i + 6, len(lines))):
                    q = lines[j].strip()
                    if q:
                        return _infer_question_pattern_from_text(q)
        return "unknown"
    q0 = (m.group(1) or "").strip()
    if not q0:
        # maybe the question is on the next line
        lines = p.splitlines()
        for i, ln in enumerate(lines):
            if ln.strip().lower().startswith("question:"):
                # handle "Question:" on same line
                rest = ln.split(":", 1)[1].strip()
                if rest:
                    return _infer_question_pattern_from_text(rest)
                for j in range(i + 1, min(i + 6, len(lines))):
                    q = lines[j].strip()
                    if q:
                        return _infer_question_pattern_from_text(q)
        return "unknown"
    return _infer_question_pattern_from_text(q0)


def _infer_question_pattern_from_text(q: str) -> str:
    s = (q or "").strip().lower()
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


def _hotpotqa_signature_from_trace(trace: str, failure_type: str, prompt: str = "") -> str:
    """
    HotpotQA signature MUST NOT include any gold.
    We build a structural signature based on:
      - failure_type
      - ans_type: yesno/entity from pred_answer_norm
      - pred_support_titles (sorted; normalized)
      - hop_pattern from #titles
      - question_pattern from prompt (if available)
    """
    ft = (failure_type or "").strip().lower() or "unknown"
    t = (trace or "").strip()

    if ft == "pass":
        return ""

    # pred_answer_norm
    pred_ans_norm = ""
    m = _HOTPOT_TRACE_PRED_ANS_RE.search(t)
    if m:
        pred_ans_norm = (m.group(1) or "").strip()

    # pred_support_titles (list repr) -> normalize each title to avoid pollution
    pred_titles: List[str] = []
    m2 = _HOTPOT_TRACE_PRED_TITLES_RE.search(t)
    if m2:
        raw = (m2.group(1) or "").strip()
        try:
            obj = ast.literal_eval(raw)
            if isinstance(obj, list):
                pred_titles = [_normalize_support_title(str(x)) for x in obj if _normalize_support_title(str(x))]
        except Exception:
            pred_titles = []
    pred_titles = sorted(set(pred_titles))

    # ans_type
    if pred_ans_norm in ("yes", "no"):
        ans_type = "yesno"
    else:
        ans_type = "entity"

    # hop_pattern (based on number of distinct titles)
    n = len(pred_titles)
    if n <= 0:
        hop_pattern = "0-hop"
    elif n == 1:
        hop_pattern = "1-hop"
    elif n == 2:
        hop_pattern = "2-hop"
    else:
        hop_pattern = ">2-hop"

    # question_pattern (from prompt if available)
    qp = _infer_question_pattern_from_prompt(prompt) if prompt else "unknown"

    # whether sf line missing (helpful for clustering)
    sf_missing = bool(_HOTPOT_TRACE_SF_MISSING_RE.search(t))

    sig = f"hotpotqa|{ft}|ans={ans_type}|hop={hop_pattern}|q={qp}|sf_missing={1 if sf_missing else 0}|titles={pred_titles}"
    return sig[:512]


def _musique_answer_type_from_norm(pred_norm: str) -> str:
    s = (pred_norm or "").strip()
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


def _musique_signature_from_trace(trace: str, failure_type: str) -> str:
    """
    MuSiQue signature MUST NOT include any gold answer.
    The runner trace is pred-side only; this parser also ignores legacy
    gold_norm fields if an old trace is passed in.
    """
    ft = (failure_type or "").strip().lower() or "unknown"
    t = (trace or "").strip()

    if ft == "pass":
        return ""

    pred_norm = ""
    m = _MUSIQUE_TRACE_PRED_RE.search(t)
    if m:
        pred_norm = (m.group(1) or "").strip()

    answer_empty = (not pred_norm) or ("answer_line=empty" in t.lower())
    ans_type = _musique_answer_type_from_norm(pred_norm)
    if ft == "parse_error":
        parse_reason = "empty_output" if "empty output" in t.lower() else "missing_or_bad_answer"
        return f"musique|parse_error|{parse_reason}|pred_empty={1 if answer_empty else 0}"[:512]

    pred_len = len(pred_norm.split()) if pred_norm else 0
    if pred_len <= 0:
        len_bucket = "0"
    elif pred_len <= 3:
        len_bucket = "1-3"
    elif pred_len <= 8:
        len_bucket = "4-8"
    else:
        len_bucket = ">8"

    return f"musique|{ft}|ans={ans_type}|pred_empty={1 if answer_empty else 0}|pred_len={len_bucket}"[:512]


def failure_signature(trace: str, dataset: str = "", failure_type: str = "") -> str:
    """
    Build a compact signature.
    - For hotpotqa: specialized signature (no gold; prompt-aware signature is done in make_case).
    - Otherwise: use normalized traceback heuristics (existing behavior).
    """
    ds = (dataset or "").strip().lower()

    if ds == "hotpotqa":
        # prompt-aware signature is handled in make_case (when prompt is available)
        return _hotpotqa_signature_from_trace(trace, failure_type, prompt="")

    if ds == "musique":
        return _musique_signature_from_trace(trace, failure_type)

    if ds == "alfworld":
        ft = (failure_type or "unknown").strip().lower()
        t = (trace or "").strip().lower()
        t = re.sub(r"\d+", "<N>", t)
        return f"alfworld|{ft}|{t[:360]}"[:512]

    # Default: code datasets
    nt = normalize_trace(trace)
    lines = [ln.strip() for ln in nt.splitlines() if ln.strip()]

    head = ""
    for ln in lines:
        if "AssertionError" in ln:
            head = "AssertionError"
        elif "Error" in ln or "Exception" in ln:
            head = ln

    tail = "\n".join(lines[-3:]) if len(lines) >= 3 else "\n".join(lines)
    sig = (head + "\n" + tail).strip()
    if not sig:
        sig = "unknown"
    return sig[:512]


def _sanitize_alfworld_trace_for_case(trace: str, failure_type: str) -> str:
    """Prevent legacy oracle feedback from entering graph nodes/embeddings."""
    text = str(trace or "").strip()
    lowered = text.lower()
    private_markers = (
        "required_take",
        "required_operate",
        "required_put",
        "expected_next",
        "matched_prefix",
        "need=",
    )
    if any(marker in lowered for marker in private_markers):
        ft = str(failure_type or "unknown").strip().lower()
        return f"{ft}: non-oracle structural failure"
    return text


# ===========================
# Diff utilities
# ===========================
def unified_diff(code_fail: str, code_success: str, n: int = 3, max_lines: int = 120) -> str:
    """
    Standard unified diff (truncated). Intended for code datasets.
    """
    diff = difflib.unified_diff(
        (code_fail or "").splitlines(),
        (code_success or "").splitlines(),
        fromfile="fail.py",
        tofile="fix.py",
        lineterm="",
        n=n,
    )
    diff_lines = list(diff)
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + ["... <TRUNCATED>"]
    return "\n".join(diff_lines)


# ===========================
# ALFWorld action diff
# ===========================
def _alfworld_strip_object_instance(name: str) -> str:
    toks = re.sub(r"\s+", " ", (name or "").strip().lower()).split()
    while toks and toks[-1].isdigit():
        toks.pop()
    return " ".join(toks).strip()


def _alfworld_canonical_action_for_diff(action: str) -> str:
    s = re.sub(r"\s+", " ", (action or "").strip().lower())
    if not s:
        return ""

    for prefix, canon_prefix in (
        ("go to ", "go to "),
        ("navigate to ", "go to "),
        ("open ", "open "),
        ("close ", "close "),
        ("search ", "examine "),
        ("examine ", "examine "),
        ("inspect ", "examine "),
        ("check ", "examine "),
        ("look in ", "examine "),
        ("look into ", "examine "),
        ("use ", "use "),
    ):
        if s.startswith(prefix):
            return canon_prefix + s[len(prefix):].strip()

    m = re.match(r"^(?:take|pick up|get) (.+?) from (.+)$", s)
    if m:
        obj = _alfworld_strip_object_instance(m.group(1))
        loc = re.sub(r"\s+", " ", m.group(2).strip().lower())
        return f"take {obj} from {loc}"

    m = re.match(r"^(?:put|place) (.+?) (?:in/on|into|in|on|onto) (.+)$", s)
    if m:
        obj = _alfworld_strip_object_instance(m.group(1))
        loc = re.sub(r"\s+", " ", m.group(2).strip().lower())
        return f"put {obj} in/on {loc}"

    m = re.match(r"^(?:clean|rinse|wash|heat|cool) (.+?) with (.+)$", s)
    if m:
        op = s.split(" ", 1)[0]
        op = {"rinse": "clean", "wash": "clean"}.get(op, op)
        obj = _alfworld_strip_object_instance(m.group(1))
        loc = re.sub(r"\s+", " ", m.group(2).strip().lower())
        return f"{op} {obj} with {loc}"

    return s


def _alfworld_actions(text: str) -> List[str]:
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
        s = _alfworld_canonical_action_for_diff(s)
        if s:
            out.append(s)
    return out


def alfworld_diff(fail_text: str, fix_text: str, *, max_lines: int = 80) -> str:
    a = _alfworld_actions(fail_text)
    b = _alfworld_actions(fix_text)
    diff = list(difflib.unified_diff(a, b, fromfile="warning", tofile="golden", lineterm=""))
    if len(diff) > max_lines:
        diff = diff[:max_lines] + ["... <TRUNCATED>"]
    return "\n".join(diff).strip()


# ===========================
# HotpotQA diff (no gold injected)
# ===========================
_HOTPOT_FINAL_RE = re.compile(r"^\s*Final\s*Answer\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_HOTPOT_SF_RE = re.compile(r"^\s*Supporting\s*Facts\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)

# strict: Title[12]
_HOTPOT_SF_ITEM_RE = re.compile(r"\s*(.+?)\s*\[\s*(\d+)\s*\]\s*")
# tolerant: search anywhere
_HOTPOT_SF_ITEM_SEARCH_RE = re.compile(r"(.+?)\[\s*(\d+)\s*\]")
# strip one layer wrapper
_HOTPOT_SF_WRAPPER_RE = re.compile(r"^\s*[\[\(<]\s*(.*?)\s*[\]\)>]\s*$")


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


def _hotpot_extract_final(text: str) -> Optional[str]:
    if not text:
        return None
    m = _HOTPOT_FINAL_RE.search(text)
    if not m:
        return None
    s = (m.group(1) or "").strip()
    return s if s else None


def _hotpot_extract_sf(text: str) -> List[Tuple[str, int]]:
    """
    Tolerant supporting-facts parser:
      Supporting Facts: TitleA[2], TitleB[0]
      Supporting Facts: <TitleA[2], TitleB[0]>
      Supporting Facts: [TitleA[2], TitleB[0]]
      Supporting Facts: Title = TitleA[2], TitleB[0]
    Missing line -> [].
    """
    if not text:
        return []
    m = _HOTPOT_SF_RE.search(text)
    if not m:
        return []
    raw = (m.group(1) or "").strip()
    if not raw:
        return []

    whole = _hotpot_strip_wrappers(raw).replace(";", ",")
    parts = [p.strip() for p in whole.split(",") if p.strip()]

    items: List[Tuple[str, int]] = []
    for part in parts:
        token = _hotpot_strip_wrappers(part)

        # tolerate "Title = ..."
        if "=" in token:
            left, right = token.split("=", 1)
            if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
                token = right.strip()
        if ":" in token:
            left, right = token.split(":", 1)
            if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
                token = right.strip()

        token = token.strip()

        mm = _HOTPOT_SF_ITEM_RE.fullmatch(token)
        if mm:
            title = _normalize_support_title(mm.group(1))
            try:
                sid = int(mm.group(2))
            except Exception:
                continue
            if title:
                items.append((title, sid))
            continue

        mm2 = _HOTPOT_SF_ITEM_SEARCH_RE.search(token)
        if mm2:
            title = _normalize_support_title(mm2.group(1))
            try:
                sid = int(mm2.group(2))
            except Exception:
                continue
            if title:
                items.append((title, sid))
            continue

    return items

def hotpotqa_diff(fail_text: str, fix_text: str, *, max_lines: int = 60) -> str:
    """
    HotpotQA fixed_by diff:
      - NO gold injected
      - Only uses fail vs fix attempts
      - Structured delta over:
          * Final Answer
          * Supporting Facts set (remove/add items)
    """
    a_ans = _hotpot_extract_final(fail_text) or "<NONE>"
    b_ans = _hotpot_extract_final(fix_text) or "<NONE>"

    a_sf = set(_hotpot_extract_sf(fail_text))
    b_sf = set(_hotpot_extract_sf(fix_text))

    removed = sorted(a_sf - b_sf)
    added = sorted(b_sf - a_sf)

    a_titles = sorted({_normalize_support_title(t) for (t, _) in a_sf if _normalize_support_title(t)})
    b_titles = sorted({_normalize_support_title(t) for (t, _) in b_sf if _normalize_support_title(t)})

    lines: List[str] = [
        "[HOTPOTQA-FIXED_BY]",
        f"answer: {a_ans} -> {b_ans}",
        f"pred_support_titles: {a_titles} -> {b_titles}",
    ]

    if removed:
        lines.append("remove_evidence:")
        for t, i in removed[:max_lines]:
            tt = _normalize_support_title(t)
            lines.append(f"- {tt}[{i}]")
    if added:
        lines.append("add_evidence:")
        for t, i in added[:max_lines]:
            tt = _normalize_support_title(t)
            lines.append(f"+ {tt}[{i}]")

    new_titles = [t for t in b_titles if t not in a_titles]
    if new_titles and len(b_titles) >= 2:
        lines.append("bridge_hint:")
        for t in new_titles[:10]:
            lines.append(f"+ add bridge {t}")

    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["... <TRUNCATED>"]

    return "\n".join(lines).strip()


_MUSIQUE_ANSWER_RE = re.compile(r"^\s*(?:Final\s*)?Answer\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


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


def musique_diff(fail_text: str, fix_text: str, *, max_lines: int = 60) -> str:
    """
    MuSiQue fixed_by diff:
      - NO gold injected
      - depends only on failed vs successful model outputs
      - records answer delta plus a compact reasoning delta
    """
    a_ans = _qa_normalize_answer(_musique_extract_answer(fail_text)) or "<NONE>"
    b_ans = _qa_normalize_answer(_musique_extract_answer(fix_text)) or "<NONE>"
    delta = unified_diff(fail_text, fix_text, n=2, max_lines=max_lines)
    lines = [
        "[MUSIQUE-FIXED_BY]",
        f"answer: {a_ans} -> {b_ans}",
        "reasoning_delta:",
        delta if delta else "<EMPTY>",
    ]
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["... <TRUNCATED>"]
    return "\n".join(lines).strip()




# ===========================
# Case builder
# ===========================
def make_case(trial: Dict[str, Any]) -> Dict[str, Any]:
    """
    trial must include:
      - task_id
      - attempt_id
      - code (generated completion, answer, or action sequence)
      - feedback: {passed, trace, failure_type}

    Optional:
      - dataset
      - prompt (recommended for retrieval & signature)
      - task_type, difficulty, num_steps (used by ALFWorld retrieval)
      - created_at
    """
    fb = trial.get("feedback", {}) or {}
    passed = bool(fb.get("passed", False))
    zone = "golden" if passed else "warning"

    dataset = (trial.get("dataset") or "").strip().lower()
    failure_type = fb.get("failure_type", "unknown")
    trace = fb.get("trace", "") or ""
    if dataset == "alfworld":
        trace = _sanitize_alfworld_trace_for_case(trace, failure_type)

    # Signature:
    # - keep existing behavior for code datasets
    # - for hotpotqa: prompt-aware signature (structural; no gold)
    if passed:
        sig = ""
    else:
        if dataset == "hotpotqa":
            sig = _hotpotqa_signature_from_trace(trace, failure_type, prompt=(trial.get("prompt") or ""))
        else:
            sig = failure_signature(trace, dataset=dataset, failure_type=failure_type)

    # Stable id (deterministic for same task/attempt/zone)
    h = hashlib.sha1(
        (trial["task_id"] + "|" + str(trial["attempt_id"]) + "|" + zone).encode("utf-8")
    ).hexdigest()[:16]
    case_id = f"case_{h}"

    case = {
        "case_id": case_id,
        "task_id": trial["task_id"],
        "attempt_id": trial["attempt_id"],
        "zone": zone,
        "failure_type": failure_type,
        "failure_signature": sig,
        "code": trial.get("code", ""),
        "created_at": trial.get("created_at"),
    }

    # Carry dataset/prompt for retrieval & analysis (safe for jsonl schema extension)
    if dataset:
        case["dataset"] = dataset
    if "prompt" in trial and isinstance(trial["prompt"], str):
        case["prompt"] = trial["prompt"]
    for key in ("task_type", "difficulty"):
        value = str(trial.get(key) or "").strip().lower()
        if value:
            case[key] = value
    if trial.get("num_steps") is not None:
        try:
            case["num_steps"] = int(trial.get("num_steps"))
        except (TypeError, ValueError):
            pass

    # -------------------------------------------------
    # NEW: HotpotQA - extract & normalize support fields BEFORE writing case
    # -------------------------------------------------
    if dataset == "hotpotqa":
        code_text = trial.get("code", "") or ""
        sf = _hotpot_extract_sf(code_text)  # tolerant parse
        if sf:
            clean_sf: List[Tuple[str, int]] = []
            titles: List[str] = []
            for t, sid in sf:
                tt = _normalize_support_title(t)
                if not tt:
                    continue
                try:
                    ii = int(sid)
                except Exception:
                    continue
                clean_sf.append((tt, ii))
                titles.append(tt)

            if clean_sf:
                case["supporting_facts"] = clean_sf
                case["support_titles"] = sorted(set(titles))
            else:
                case["supporting_facts"] = []
                case["support_titles"] = []
        else:
            case["supporting_facts"] = []
            case["support_titles"] = []

    return case


def case_retrieval_text(c: Dict[str, Any]) -> str:
    prompt = (c.get("prompt") or "").strip()
    if prompt:
        return prompt
    return (f"{c.get('task_id','')}\n{c.get('failure_signature') or ''}").strip()
