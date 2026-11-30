# runner.py
from typing import Dict, Any, List, Optional, Tuple, Union
import subprocess
import tempfile
import time
import sys
import os
import re
import string

import config
from dataset import resolve_dataset


def _classify_failure(trace: str) -> str:
    if not trace:
        return "unknown"
    if "SyntaxError" in trace:
        return "syntax"
    if "AssertionError" in trace:
        return "assert"
    if "TimeoutExpired" in trace or "timed out" in trace or "TIMEOUT" in trace:
        return "timeout"
    if "Traceback" in trace or "Exception" in trace:
        return "exception"
    return "unknown"


def _build_program(problem: Dict[str, Any], completion_code: str) -> str:
    """
    HumanEval runner:
      1) defines the candidate function (prompt + completion)
      2) defines tests (problem["test"])
      3) runs check(candidate)
    """
    prompt = problem["prompt"]
    test_code = problem["test"]
    entry = problem["entry_point"]

    program = (
        prompt
        + completion_code
        + "\n\n"
        + test_code
        + "\n\n"
        + f"check({entry})\n"
        + "print('PASS')\n"
    )
    return program


def run_humaneval(problem: Dict[str, Any], completion_code: str) -> Dict[str, Any]:
    """
    Runs HumanEval test in a subprocess (Windows-safe).
    Output: {"passed", "trace", "failure_type", "time_ms"}
    """
    start = time.time()
    program = _build_program(problem, completion_code)

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)

        try:
            cp = subprocess.run(
                [sys.executable, path],
                capture_output=True,
                text=True,
                timeout=float(config.TIMEOUT_SECONDS),
            )
            elapsed_ms = int((time.time() - start) * 1000)

            stdout = (cp.stdout or "").strip()
            stderr = (cp.stderr or "").strip()

            passed = (cp.returncode == 0) and ("PASS" in stdout)

            trace = ""
            if not passed:
                trace = (stderr if stderr else stdout)[:8000]

            failure_type = "pass" if passed else _classify_failure(trace)

            return {
                "passed": passed,
                "trace": trace,
                "failure_type": failure_type,
                "time_ms": elapsed_ms,
            }

        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.time() - start) * 1000)
            trace = f"TIMEOUT: exceeded {config.TIMEOUT_SECONDS}s"
            return {
                "passed": False,
                "trace": trace,
                "failure_type": "timeout",
                "time_ms": elapsed_ms,
            }
        except Exception as e:
            elapsed_ms = int((time.time() - start) * 1000)
            trace = f"exception: {e}"
            return {
                "passed": False,
                "trace": trace[:8000],
                "failure_type": "exception",
                "time_ms": elapsed_ms,
            }


# ---------------------------
# EvalPlus / HumanEval+
# ---------------------------
_EVALPLUS_GROUNDTRUTH_CACHE: Dict[str, Dict[str, Any]] = {}


def _as_input_list(raw: Any) -> List[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    return list(raw)


def _evalplus_groundtruth(problem: Dict[str, Any]) -> Dict[str, Any]:
    """Compute and cache the official EvalPlus oracle outputs for one task."""
    task_id = str(problem.get("task_id") or problem.get("entry_point") or "")
    if task_id in _EVALPLUS_GROUNDTRUTH_CACHE:
        return _EVALPLUS_GROUNDTRUTH_CACHE[task_id]

    from evalplus.gen.util import trusted_exec

    reference = str(problem["prompt"]) + str(problem["canonical_solution"])
    entry_point = str(problem["entry_point"])
    base_output, base_time = trusted_exec(
        reference,
        _as_input_list(problem.get("base_input")),
        entry_point,
        record_time=True,
    )
    plus_output, plus_time = trusted_exec(
        reference,
        _as_input_list(problem.get("plus_input")),
        entry_point,
        record_time=True,
    )
    groundtruth = {
        "base": base_output,
        "base_time": base_time,
        "plus": plus_output,
        "plus_time": plus_time,
    }
    _EVALPLUS_GROUNDTRUTH_CACHE[task_id] = groundtruth
    return groundtruth


# Comparator logic adapted from EvalPlus for Windows. See THIRD_PARTY_NOTICES.md.
def _evalplus_windows_suite(
    solution: str,
    inputs: List[Any],
    entry_point: str,
    expected: List[Any],
    atol: float,
    ref_time: List[float],
) -> Tuple[str, List[bool], str]:
    """Run one EvalPlus suite on Windows, where upstream requires ``resource``."""
    import json
    import pickle

    time_limits = [max(1.0, 4.0 * float(value)) for value in ref_time]
    timeout_cap = float(os.getenv("EVALPLUS_TIMEOUT_PER_TASK", "60"))
    timeout = min(timeout_cap, sum(time_limits)) + 2.0
    marker = "__EVALPLUS_RESULT__="

    with tempfile.TemporaryDirectory() as td:
        payload_path = os.path.join(td, "payload.pkl")
        program_path = os.path.join(td, "evalplus_check.py")
        with open(payload_path, "wb") as f:
            pickle.dump(
                {
                    "solution": solution,
                    "inputs": inputs,
                    "entry_point": entry_point,
                    "expected": expected,
                    "atol": atol,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        program = f'''\
import copy
import json
import math
import pickle
import sys

import numpy as np
from evalplus.eval.utils import reliability_guard, swallow_io

MARKER = {marker!r}
with open({payload_path!r}, "rb") as f:
    payload = pickle.load(f)

# Upstream EvalPlus imports the Unix-only ``resource`` module when applying a
# memory limit. All other destructive-operation guards work on Windows.
reliability_guard(maximum_memory_bytes=None)
emit = print


def is_floats(value):
    if isinstance(value, float):
        return True
    if isinstance(value, (list, tuple)) and value:
        return all(isinstance(item, float) for item in value)
    if isinstance(value, np.ndarray):
        return value.dtype == np.float64 or value.dtype == np.float32
    return False


def poly(coefficients, x):
    return sum(coeff * math.pow(x, i) for i, coeff in enumerate(coefficients))


try:
    namespace = {{}}
    with swallow_io():
        exec(payload["solution"], namespace)
    fn = namespace[payload["entry_point"]]
    local_atol = payload["atol"]
    for idx, (inp, expected) in enumerate(zip(payload["inputs"], payload["expected"])):
        with swallow_io():
            output = fn(*copy.deepcopy(inp))
        exact_match = output == expected
        if isinstance(exact_match, np.ndarray):
            exact_match = bool(np.all(exact_match))

        if payload["entry_point"] == "find_zero":
            assert abs(poly(*inp, output)) <= local_atol
            continue

        if local_atol == 0 and is_floats(expected):
            local_atol = 1e-6
        if not exact_match and local_atol != 0:
            assert type(output) == type(expected)
            if isinstance(expected, (list, tuple)):
                assert len(output) == len(expected)
            assert np.allclose(output, expected, rtol=1e-7, atol=local_atol)
        else:
            assert exact_match
    emit(MARKER + json.dumps({{"status": "pass", "completed": len(payload["inputs"])}}))
except BaseException as exc:
    emit(MARKER + json.dumps({{
        "status": "fail",
        "completed": locals().get("idx", -1) + 1,
        "error": f"{{type(exc).__name__}}: {{exc}}",
    }}))
    raise SystemExit(1)
'''
        with open(program_path, "w", encoding="utf-8") as f:
            f.write(program)

        try:
            cp = subprocess.run(
                [sys.executable, program_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return "timeout", [], f"timeout after {timeout:.2f}s"

        payload_result = None
        for line in reversed((cp.stdout or "").splitlines()):
            if line.startswith(marker):
                try:
                    payload_result = json.loads(line[len(marker):])
                except json.JSONDecodeError:
                    payload_result = None
                break
        if payload_result is None:
            error = (cp.stderr or cp.stdout or "missing EvalPlus result marker")[:2000]
            return "fail", [], error

        completed = max(0, min(int(payload_result.get("completed", 0)), len(inputs)))
        if payload_result.get("status") == "pass" and cp.returncode == 0:
            return "pass", [True] * len(inputs), ""
        details = [True] * max(0, completed - 1)
        if completed:
            details.append(False)
        return "fail", details, str(payload_result.get("error") or "failed")[:2000]


def _run_evalplus_suite(
    solution: str,
    inputs: List[Any],
    entry_point: str,
    expected: List[Any],
    atol: float,
    ref_time: List[float],
) -> Tuple[str, List[bool], str]:
    if os.name == "nt":
        return _evalplus_windows_suite(
            solution,
            inputs,
            entry_point,
            expected,
            atol,
            ref_time,
        )

    from evalplus.eval import untrusted_check

    status, details = untrusted_check(
        "humaneval",
        solution,
        inputs,
        entry_point,
        expected=expected,
        atol=atol,
        ref_time=ref_time,
        fast_check=True,
    )
    return status, list(details), ""


def _run_evalplus_official(problem: Dict[str, Any], completion_code: str) -> Dict[str, Any]:
    """Judge a HumanEval+ completion with EvalPlus' official base and plus checks."""
    try:
        groundtruth = _evalplus_groundtruth(problem)
    except Exception as exc:
        return {
            "passed": False,
            "trace": f"judge_error: failed to compute EvalPlus ground truth: {type(exc).__name__}: {exc}"[:8000],
            "failure_type": "judge_error",
            "time_ms": 0,
        }

    solution = str(problem["prompt"]) + completion_code
    entry_point = str(problem["entry_point"])
    base_inputs = _as_input_list(problem.get("base_input"))
    plus_inputs = _as_input_list(problem.get("plus_input"))
    atol = float(problem.get("atol", 0.0) or 0.0)
    start = time.time()

    try:
        base_status, base_details, base_error = _run_evalplus_suite(
            solution,
            base_inputs,
            entry_point,
            groundtruth["base"],
            atol,
            groundtruth["base_time"],
        )
        plus_status, plus_details, plus_error = _run_evalplus_suite(
            solution,
            plus_inputs,
            entry_point,
            groundtruth["plus"],
            atol,
            groundtruth["plus_time"],
        )
    except Exception as exc:
        elapsed_ms = int((time.time() - start) * 1000)
        return {
            "passed": False,
            "trace": f"judge_error: EvalPlus checker failed: {type(exc).__name__}: {exc}"[:8000],
            "failure_type": "judge_error",
            "time_ms": elapsed_ms,
        }

    elapsed_ms = int((time.time() - start) * 1000)
    passed = base_status == "pass" and plus_status == "pass"
    base_completed = len(base_details)
    plus_completed = len(plus_details)
    trace = "" if passed else (
        f"EvalPlus base_status={base_status} ({base_completed}/{len(base_inputs)} tests), "
        f"plus_status={plus_status} ({plus_completed}/{len(plus_inputs)} tests); "
        f"base_error={base_error or '-'}; plus_error={plus_error or '-'}"
    )
    failure_type = "pass" if passed else (
        "timeout" if base_status == "timeout" or plus_status == "timeout" else "assert"
    )
    return {
        "passed": passed,
        "trace": trace,
        "failure_type": failure_type,
        "time_ms": elapsed_ms,
        "evalplus_official": True,
        "evalplus_checker": "windows_compatible" if os.name == "nt" else "official",
        "base_status": base_status,
        "plus_status": plus_status,
        "base_tests": len(base_inputs),
        "plus_tests": len(plus_inputs),
    }


def run_evalplus(problem: Dict[str, Any], completion_code: str) -> Dict[str, Any]:
    """
    Run HumanEval+ with EvalPlus' official base + extra-test semantics.

    Official EvalPlus records also contain a HumanEval-style ``test`` field, so
    enhanced inputs must take precedence. A local compatibility row falls back
    to the original HumanEval runner only when it has no EvalPlus inputs.
    """
    if not problem.get("canonical_solution"):
        return {
            "passed": False,
            "trace": "judge_error: missing canonical_solution for EvalPlus problem",
            "failure_type": "judge_error",
            "time_ms": 0,
        }

    base_inputs = _as_input_list(problem.get("base_input"))
    plus_inputs = _as_input_list(problem.get("plus_input"))
    if base_inputs and plus_inputs:
        return _run_evalplus_official(problem, completion_code)

    if problem.get("test") and not base_inputs and not plus_inputs:
        return run_humaneval(problem, completion_code)

    if not base_inputs or not plus_inputs:
        return {
            "passed": False,
            "trace": "judge_error: EvalPlus requires non-empty base_input and plus_input",
            "failure_type": "judge_error",
            "time_ms": 0,
        }


# ---------------------------
# HotpotQA
# ---------------------------
_HOTPOT_FINAL_RE = re.compile(r"^\s*Final\s*Answer\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_HOTPOT_SF_RE = re.compile(r"^\s*Supporting\s*Facts\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)

# strict: Title[12] with fullmatch
_HOTPOT_SF_ITEM_RE = re.compile(r"\s*(.+?)\s*\[\s*(\d+)\s*\]\s*")

# tolerant: search anywhere inside the token
_HOTPOT_SF_ITEM_SEARCH_RE = re.compile(r"(.+?)\[\s*(\d+)\s*\]")

# strip one layer of wrapper around a whole list or a token
_HOTPOT_SF_WRAPPER_RE = re.compile(r"^\s*[\[\(<]\s*(.*?)\s*[\]\)>]\s*$")


def _hotpot_normalize_answer(s: str) -> str:
    """
    HotpotQA-style normalization (SQuAD-like):
      - lower
      - remove punctuation
      - remove articles (a/an/the)
      - collapse whitespace
    """
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)            # remove punctuation
    s = re.sub(r"\b(a|an|the)\b", " ", s)     # remove articles
    s = " ".join(s.split())                  # collapse whitespace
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


def _hotpot_parse_final_answer(output_text: str) -> Optional[str]:
    if not output_text:
        return None
    m = _HOTPOT_FINAL_RE.search(output_text)
    if not m:
        return None
    ans = (m.group(1) or "").strip()
    return ans if ans else None


def _hotpot_parse_supporting_facts(output_text: str) -> Optional[List[Tuple[str, int]]]:
    """
    Parse variants such as:
      Supporting Facts: TitleA[2], TitleB[0]
      Supporting Facts: <TitleA[2], TitleB[0]>
      Supporting Facts: [TitleA[2], TitleB[0]]
      Supporting Facts: Title = TitleA[2], TitleB[0]

    Returns list of (title, sent_id). If line missing -> None.
    If line present but nothing parsed -> [].
    """
    if not output_text:
        return None
    m = _HOTPOT_SF_RE.search(output_text)
    if not m:
        return None

    raw = (m.group(1) or "").strip()
    if not raw:
        return []

    # IMPORTANT: do NOT strip "[]" globally; only unwrap one wrapper layer if present.
    whole = _hotpot_strip_wrappers(raw)

    tmp = whole.replace(";", ",")
    parts = [p.strip() for p in tmp.split(",") if p.strip()]

    items: List[Tuple[str, int]] = []
    for part in parts:
        token = _hotpot_strip_wrappers(part).strip()

        # tolerate "Title = ..." / "title: ..."
        if "=" in token:
            left, right = token.split("=", 1)
            if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
                token = right.strip()
        if ":" in token:
            left, right = token.split(":", 1)
            if left.strip().lower() in ("title", "supporting fact", "supporting facts"):
                token = right.strip()

        # strict fullmatch first (token should still contain the closing ']')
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

        # tolerant search fallback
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



def _hotpot_gold_support_set(problem: Dict[str, Any]) -> Optional[set]:
    """
    Gold supporting facts are stored in problem["meta"]["supporting_facts"]
    HuggingFace format:
      {"title": [...], "sent_id": [...]}
    Return a set of (title, sent_id) tuples.
    """
    meta = problem.get("meta") or {}
    sf = meta.get("supporting_facts", None)
    if sf is None:
        return None

    if isinstance(sf, dict) and "title" in sf and "sent_id" in sf:
        titles = sf.get("title") or []
        sids = sf.get("sent_id") or []
        out = set()
        for t, i in zip(titles, sids):
            try:
                out.add((str(t), int(i)))
            except Exception:
                continue
        return out

    if isinstance(sf, list):
        out = set()
        for x in sf:
            if isinstance(x, (list, tuple)) and len(x) == 2:
                try:
                    out.add((str(x[0]), int(x[1])))
                except Exception:
                    continue
        return out

    return None


def run_hotpotqa(problem: Dict[str, Any], output_text: str) -> Dict[str, Any]:
    """
    HotpotQA judge (no subprocess).

    - Gold answer/supporting facts are used ONLY internally for judging.
    - trace NEVER exposes gold answer or gold supporting facts.

    Output:
      {"passed","trace","failure_type","time_ms"}
      failure_type in {"pass","parse_error","wrong_answer","wrong_support","both_wrong"}
    """
    start = time.time()

    pred_ans_raw = _hotpot_parse_final_answer(output_text)
    pred_sf_list = _hotpot_parse_supporting_facts(output_text)  # None if missing line

    elapsed_ms = int((time.time() - start) * 1000)

    if pred_ans_raw is None:
        return {
            "passed": False,
            "trace": "parse_error: missing 'Final Answer:' line",
            "failure_type": "parse_error",
            "time_ms": elapsed_ms,
        }

    # gold used internally only
    gold_ans_raw = problem.get("answer", "")

    pred_ans_norm = _hotpot_normalize_answer(pred_ans_raw)
    gold_ans_norm = _hotpot_normalize_answer(gold_ans_raw)

    ans_em = (pred_ans_norm != "") and (pred_ans_norm == gold_ans_norm)
    passed = bool(ans_em)

    # supporting facts (optional)
    gold_sf_set = _hotpot_gold_support_set(problem)

    pred_sf_titles: List[str] = []
    sf_em: Optional[bool] = None
    sf_parse_n: int = -1

    if pred_sf_list is None:
        # allowed but recorded
        sf_em = None
        sf_parse_n = -1
    else:
        sf_parse_n = len(pred_sf_list)
        pred_sf_set = set(pred_sf_list)
        pred_sf_titles = sorted({_hotpot_normalize_title(t) for (t, _) in pred_sf_set if _hotpot_normalize_title(t)})
        if gold_sf_set is not None:
            sf_em = (pred_sf_set == gold_sf_set)

    # failure_type logic (passed depends ONLY on answer EM)
    if not passed:
        if (pred_sf_list is not None) and (gold_sf_set is not None) and (sf_em is False):
            failure_type = "both_wrong"
        else:
            failure_type = "wrong_answer"
    else:
        if pred_sf_list is None:
            failure_type = "wrong_support"
        elif sf_em is False:
            failure_type = "wrong_support"
        else:
            failure_type = "pass"

    # trace: pred-side only + metrics (no gold leakage)
    parts = [
        f"pred_answer_norm={pred_ans_norm}",
        f"pred_support_titles={pred_sf_titles}",
        f"ans_em={1 if ans_em else 0}",
    ]
    if sf_em is not None:
        parts.append(f"sf_em={1 if sf_em else 0}")
    if pred_sf_list is None:
        parts.append("supporting_facts_line=missing")
    else:
        parts.append(f"sf_parse_n={sf_parse_n}")

    trace = " | ".join(parts)

    return {
        "passed": passed,
        "trace": trace[:8000] if failure_type != "pass" else "",
        "failure_type": failure_type,
        "time_ms": elapsed_ms,
    }


# ---------------------------
# MuSiQue
# ---------------------------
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
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _musique_parse_answer(text: str) -> Optional[str]:
    if not text:
        return None
    m = _MUSIQUE_ANSWER_RE.search(text)
    if m:
        return m.group(1).strip()
    return None


def run_musique(problem: Dict[str, Any], output_text: str) -> Dict[str, Any]:
    """
    MuSiQue judge using exact match after QA normalization.

    Gold answers are used only internally for judging. The returned trace is
    pred-side only so downstream memory hints cannot leak gold answers.
    """
    start = time.time()
    gold_ans = problem.get("answer", "")
    pred_ans = _musique_parse_answer(output_text)
    elapsed_ms = int((time.time() - start) * 1000)

    if pred_ans is None:
        lines = (output_text or "").strip().splitlines()
        if lines:
            pred_ans = lines[-1].strip()
        else:
            return {
                "passed": False,
                "trace": "parse_error: empty output",
                "failure_type": "parse_error",
                "time_ms": elapsed_ms,
            }

    norm_gold = _qa_normalize_answer(gold_ans)
    norm_pred = _qa_normalize_answer(pred_ans)
    passed = (norm_pred == norm_gold) and (norm_gold != "")

    if not passed and len(norm_pred) > 2 and len(norm_gold) > 2:
        passed = norm_pred in norm_gold or norm_gold in norm_pred

    trace_parts = [
        f"pred_norm={norm_pred}",
        f"ans_em={1 if passed else 0}",
    ]
    if not norm_pred:
        trace_parts.append("answer_line=empty")
    trace = " | ".join(trace_parts)
    return {
        "passed": passed,
        "trace": trace[:8000] if not passed else "",
        "failure_type": "pass" if passed else "wrong_answer",
        "time_ms": elapsed_ms,
    }


# ---------------------------
# ALFWorld trajectory generation
# ---------------------------
def _alfworld_normalize_action(a: str) -> str:
    s = (a or "").strip().lower()
    return re.sub(r"\s+", " ", s)


def _alfworld_parse_actions(output_text: str) -> List[str]:
    if not output_text:
        return []
    lines: List[str] = []
    for ln in output_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"^[-*]\s+", "", s)
        s = re.sub(r"^\d+[\.)]\s+", "", s)
        s = re.sub(r"^act:\s*", "", s, flags=re.IGNORECASE)
        if s.lower().startswith("cause:"):
            continue
        lines.append(s)
    return lines


def _alfworld_collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower()).strip()


def _alfworld_strip_object_instance(name: str) -> str:
    toks = _alfworld_collapse_ws(name).split()
    while toks and toks[-1].isdigit():
        toks.pop()
    return " ".join(toks).strip()


def _alfworld_public_object_key(name: str) -> str:
    """Normalize public object mentions without consulting an expert trace."""
    key = _alfworld_strip_object_instance(name).strip(" .,;:!?\"'")
    key = re.sub(r"^(?:a|an|the|some|two|2)\s+", "", key).strip()
    aliases = {
        "bootss": "boot",
        "boots": "boot",
        "boxs": "box",
        "knifes": "knife",
        "knives": "knife",
        "butterknifes": "butterknife",
        "butterknives": "butterknife",
    }
    if key in aliases:
        return aliases[key]
    if key.endswith("ies") and len(key) > 4:
        return key[:-3] + "y"
    if re.search(r"(?:ches|shes|xes|zes)$", key):
        return key[:-2]
    if key.endswith("s") and not key.endswith("ss") and len(key) > 3:
        return key[:-1]
    return key


def _alfworld_object_instance_key(name: str) -> str:
    """Keep a public object instance id while normalizing its object type.

    ``_alfworld_public_object_key`` intentionally maps ``apple 1`` and
    ``apple 2`` to ``apple`` for goal matching.  Execution-state validation
    needs the stronger identity so that one held instance cannot satisfy two
    deliveries in ``pick_two``.
    """
    raw = _alfworld_collapse_ws(name).strip(" .,;:!?\"'")
    raw = re.sub(r"^(?:a|an|the|some|two|2)\s+", "", raw).strip()
    match = re.match(r"^(.*?)(?:\s+(\d+))?$", raw)
    base = _alfworld_public_object_key(match.group(1) if match else raw)
    instance_id = (match.group(2) if match else "") or ""
    return f"{base} {instance_id}".strip()


def _alfworld_objects_match(left: str, right: str) -> bool:
    return bool(left and right) and _alfworld_public_object_key(left) == _alfworld_public_object_key(right)


def _alfworld_parse_action_struct(action: str) -> Dict[str, Any]:
    raw = _alfworld_collapse_ws(action)
    if not raw:
        return {"kind": "invalid", "raw": "", "canon": ""}

    # Common natural rendering of an examine task. Normalize it to the public
    # lamp-use phase before the generic ``examine <target>`` parser consumes it.
    m = re.match(
        r"^(?:examine|inspect|look at) (.+?) (?:with|under|using) (.+)$",
        raw,
    )
    if m:
        obj = _alfworld_public_object_key(m.group(1))
        loc = _alfworld_collapse_ws(m.group(2))
        return {
            "kind": "use",
            "object": obj,
            "target": loc,
            "location": loc,
            "raw": raw,
            "canon": f"use {loc}",
        }

    m = re.match(r"^use (.+?) to (?:examine|inspect|look at) (.+)$", raw)
    if m:
        loc = _alfworld_collapse_ws(m.group(1))
        obj = _alfworld_public_object_key(m.group(2))
        return {
            "kind": "use",
            "object": obj,
            "target": loc,
            "location": loc,
            "raw": raw,
            "canon": f"use {loc}",
        }

    for prefix, kind, canon_prefix in (
        ("go to ", "go", "go to"),
        ("navigate to ", "go", "go to"),
        ("open ", "open", "open"),
        ("close ", "close", "close"),
        ("search ", "examine", "examine"),
        ("examine ", "examine", "examine"),
        ("inspect ", "examine", "examine"),
        ("check ", "examine", "examine"),
        ("look in ", "examine", "examine"),
        ("look into ", "examine", "examine"),
        ("use ", "use", "use"),
    ):
        if raw.startswith(prefix):
            target = _alfworld_collapse_ws(raw[len(prefix):])
            return {
                "kind": kind,
                "target": target,
                "location": target,
                "raw": raw,
                "canon": f"{canon_prefix} {target}",
            }

    m = re.match(r"^(?:take|pick up|get) (.+?) from (.+)$", raw)
    if m:
        obj = _alfworld_public_object_key(m.group(1))
        object_instance = _alfworld_object_instance_key(m.group(1))
        loc = _alfworld_collapse_ws(m.group(2))
        return {
            "kind": "take",
            "object": obj,
            "object_instance": object_instance,
            "location": loc,
            "raw": raw,
            "canon": f"take {obj} from {loc}",
        }

    m = re.match(r"^(?:put|place) (.+?) (?:in/on|into|in|on|onto) (.+)$", raw)
    if m:
        obj = _alfworld_public_object_key(m.group(1))
        object_instance = _alfworld_object_instance_key(m.group(1))
        loc = _alfworld_collapse_ws(m.group(2))
        return {
            "kind": "put",
            "object": obj,
            "object_instance": object_instance,
            "location": loc,
            "raw": raw,
            "canon": f"put {obj} in/on {loc}",
        }

    m = re.match(r"^(?:clean|rinse|wash|heat|cool) (.+?) with (.+)$", raw)
    if m:
        op = raw.split(" ", 1)[0]
        canonical_op = {"rinse": "clean", "wash": "clean"}.get(op, op)
        obj = _alfworld_public_object_key(m.group(1))
        object_instance = _alfworld_object_instance_key(m.group(1))
        loc = _alfworld_collapse_ws(m.group(2))
        return {
            "kind": "operate",
            "operation": canonical_op,
            "object": obj,
            "object_instance": object_instance,
            "location": loc,
            "raw": raw,
            "canon": f"{canonical_op} {obj} with {loc}",
        }

    return {"kind": "invalid", "raw": raw, "canon": raw}


def _alfworld_first_mismatch(pred_steps: List[Dict[str, Any]], ref_steps: List[Dict[str, Any]]) -> Tuple[int, str, str]:
    pred_c = [x.get("canon", "") for x in pred_steps]
    ref_c = [x.get("canon", "") for x in ref_steps]
    mismatch_idx = 0
    max_common = min(len(pred_c), len(ref_c))
    while mismatch_idx < max_common and pred_c[mismatch_idx] == ref_c[mismatch_idx]:
        mismatch_idx += 1
    pred_show = pred_c[mismatch_idx] if mismatch_idx < len(pred_c) else "<END>"
    ref_show = ref_c[mismatch_idx] if mismatch_idx < len(ref_c) else "<END>"
    return mismatch_idx, pred_show, ref_show


def _alfworld_find_matching_action(
    steps: List[Dict[str, Any]],
    target: Optional[Dict[str, Any]],
    *,
    start_idx: int = 0,
) -> Optional[int]:
    if not target:
        return None
    for idx in range(max(start_idx, 0), len(steps)):
        step = steps[idx]
        if step.get("kind") != target.get("kind"):
            continue
        if target.get("kind") in ("take", "put", "operate"):
            if (
                step.get("object") == target.get("object")
                and step.get("location") == target.get("location")
                and step.get("operation", "") == target.get("operation", "")
            ):
                return idx
            continue
        if step.get("location") == target.get("location"):
            return idx
    return None


def _alfworld_has_location_action_before(
    steps: List[Dict[str, Any]],
    *,
    end_idx: int,
    kind: str,
    location: str,
) -> bool:
    for idx in range(max(end_idx, 0)):
        step = steps[idx]
        if (
            step.get("executed", True)
            and step.get("kind") == kind
            and step.get("location") == location
        ):
            return True
    return False


def _alfworld_required_goal(ref_steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    take_idx = next((i for i, s in enumerate(ref_steps) if s.get("kind") == "take"), None)
    operate_idx = next((i for i, s in enumerate(ref_steps) if s.get("kind") == "operate"), None)
    put_idx = next((i for i in range(len(ref_steps) - 1, -1, -1) if ref_steps[i].get("kind") == "put"), None)
    if take_idx is None and operate_idx is None and put_idx is None:
        return {}

    goal: Dict[str, Any] = {
        "take": ref_steps[take_idx] if take_idx is not None else None,
        "operate": ref_steps[operate_idx] if operate_idx is not None else None,
        "put": ref_steps[put_idx] if put_idx is not None else None,
    }

    for label, idx in (("source", take_idx), ("operation", operate_idx), ("dest", put_idx)):
        if idx is None:
            goal[f"need_go_{label}"] = False
            goal[f"need_open_{label}"] = False
            continue
        loc = ref_steps[idx].get("location")
        goal[f"need_go_{label}"] = bool(loc) and _alfworld_has_location_action_before(ref_steps, end_idx=idx, kind="go", location=loc)
        goal[f"need_open_{label}"] = bool(loc) and _alfworld_has_location_action_before(ref_steps, end_idx=idx, kind="open", location=loc)
    return goal


def _alfworld_goal_debug(pred_steps: List[Dict[str, Any]]) -> Tuple[str, str, str]:
    pred_take = next((s.get("canon", "") for s in pred_steps if s.get("kind") == "take"), "<NONE>")
    pred_operate = next((s.get("canon", "") for s in pred_steps if s.get("kind") == "operate"), "<NONE>")
    pred_put = next((s.get("canon", "") for s in pred_steps if s.get("kind") == "put"), "<NONE>")
    return pred_take, pred_operate, pred_put


_ALFWORLD_PRIVATE_FEEDBACK_KEYS = (
    "required_take",
    "required_operate",
    "required_put",
    "expected_next",
    "matched_prefix",
    "need=",
)


def sanitize_alfworld_feedback(feedback: Dict[str, Any]) -> Dict[str, Any]:
    """Return model-visible ALFWorld feedback without reference-action details.

    ALFWorld reference trajectories are judge-only data.  In particular, fields
    such as ``required_take`` and ``expected_next`` reveal the hidden object
    location or the next gold action.  Reflection/revision baselines and EXG
    memory construction must never receive those fields.
    """
    out = dict(feedback or {})
    failure_type = str(out.get("failure_type") or "unknown").strip().lower()
    trace = str(out.get("trace") or "").strip()
    if any(key in trace.lower() for key in _ALFWORLD_PRIVATE_FEEDBACK_KEYS):
        trace = (
            f"{failure_type}: the proposed trajectory did not satisfy the task. "
            "Revise it using only the public instruction, observations, and the "
            "agent's own predicted actions."
        )
    out["trace"] = trace
    out.pop("private_trace", None)
    out.pop("oracle_trace", None)
    return out


def _alfworld_location_requires_open(location: str) -> bool:
    loc = _alfworld_collapse_ws(location)
    return bool(re.search(r"\b(cabinet|drawer|fridge|microwave|safe)\b", loc))


def _alfworld_predicted_summary(pred_steps: List[Dict[str, Any]]) -> str:
    takes = [s.get("object", "") for s in pred_steps if s.get("kind") == "take"]
    operations = [s.get("operation", "") for s in pred_steps if s.get("kind") == "operate"]
    puts = [s.get("object", "") for s in pred_steps if s.get("kind") == "put"]
    return (
        f"predicted_take_count={len(takes)} | predicted_operation_count={len(operations)} | "
        f"predicted_put_count={len(puts)}"
    )


def _alfworld_safe_failure(
    failure_type: str,
    pred_steps: List[Dict[str, Any]],
    message: str,
) -> Tuple[bool, str, str]:
    return (
        False,
        failure_type,
        f"{failure_type}: {message} | {_alfworld_predicted_summary(pred_steps)}",
    )


def _alfworld_validate_execution_state(
    pred_steps: List[Dict[str, Any]],
    *,
    task_type: str = "",
    use_target: str = "",
) -> Tuple[bool, str, str]:
    """Replay a plan with ALFWorld-like state transitions.

    Failed exploratory actions are recorded as no-ops.  They do not mutate the
    symbolic state and do not invalidate a later successful recovery suffix.
    Goal matching only considers steps annotated with ``executed=True``.
    """
    current_location = ""
    open_locations: set = set()
    closed_locations: set = set()
    inventory: Dict[str, List[str]] = {}
    object_locations: Dict[str, str] = {}
    token_objects: Dict[str, str] = {}
    generic_take_count: Dict[Tuple[str, str], int] = {}
    interaction_kinds = {"open", "close", "examine", "take", "put", "operate", "use"}

    def _explicit_instance(step: Dict[str, Any]) -> str:
        instance = str(step.get("object_instance") or "").strip().lower()
        return instance if re.search(r"\s\d+$", instance) else ""

    def _held_token(step: Dict[str, Any]) -> Optional[str]:
        obj = str(step.get("object") or "").strip().lower()
        held = inventory.get(obj, [])
        explicit = _explicit_instance(step)
        if explicit:
            return explicit if explicit in held else None
        return held[-1] if held else None

    def _located_token(step: Dict[str, Any], location: str) -> Optional[str]:
        obj = str(step.get("object") or "").strip().lower()
        explicit = _explicit_instance(step)
        if explicit:
            return explicit if object_locations.get(explicit) == location else None
        for token, token_location in reversed(list(object_locations.items())):
            if token_location == location and token_objects.get(token) == obj:
                return token
        return None

    def _blocked(step: Dict[str, Any], failure_type: str, message: str) -> None:
        step["executed"] = False
        step["execution_failure_type"] = failure_type
        step["execution_failure_message"] = message

    def _executed(step: Dict[str, Any]) -> None:
        step["executed"] = True
        step.pop("execution_failure_type", None)
        step.pop("execution_failure_message", None)

    allowed_appliances = {
        "clean": re.compile(r"\bsink\s*basin\b|\bsinkbasin\b"),
        "heat": re.compile(r"\bmicrowave\b"),
        "cool": re.compile(r"\bfridge\b|\brefrigerator\b"),
    }

    for step in pred_steps:
        kind = str(step.get("kind") or "")
        location = str(step.get("location") or "").strip().lower()
        step["executed"] = False
        if kind == "invalid":
            _blocked(
                step,
                "invalid_action",
                "a non-canonical exploratory action had no effect",
            )
            continue
        if kind == "go":
            if not location:
                _blocked(step, "invalid_action", "a navigation action must name a target")
                continue
            current_location = location
            _executed(step)
            continue
        if kind not in interaction_kinds:
            continue
        if kind == "use":
            target = _alfworld_collapse_ws(use_target)
            # The public task names a lamp category; any visible instance of
            # that category is a valid tool (e.g. desklamp 2 for desklamp 1).
            is_named_lamp = bool(target and _alfworld_objects_match(location, target))
            is_generic_lamp = bool(not target and re.search(r"\b(?:desk|floor)\s*lamp\b|\b(?:desk|floor)lamp\b", location))
            if task_type != "examine" or not (is_named_lamp or is_generic_lamp):
                _blocked(
                    step,
                    "invalid_appliance",
                    "the examine/use phase must use the lamp named by the public task",
                )
                continue
            # In the v5 public action language the named lamp is a use target,
            # but it is not consistently exposed as a navigable receptacle.
            step["held_object_types"] = sorted(obj for obj, tokens in inventory.items() if tokens)
            _executed(step)
            continue
        if not location or current_location != location:
            _blocked(
                step,
                "missing_precondition",
                "navigate to the interaction target immediately before acting there",
            )
            continue
        if kind == "open":
            open_locations.add(location)
            closed_locations.discard(location)
            _executed(step)
            continue
        if kind == "close":
            open_locations.discard(location)
            closed_locations.add(location)
            _executed(step)
            continue
        if kind in {"take", "put"} and _alfworld_location_requires_open(location):
            if location not in open_locations:
                _blocked(
                    step,
                    "missing_precondition",
                    "open the current container before taking from or putting into it",
                )
                continue

        if kind == "take":
            obj = str(step.get("object") or "").strip().lower()
            if not obj:
                _blocked(step, "invalid_action", "a take action must name an object")
                continue
            explicit = _explicit_instance(step)
            if explicit:
                # v5 uses instance id 99 as an unresolved/failed search
                # placeholder in recovery trajectories. It is not a real held
                # object and therefore must not contaminate inventory.
                if explicit.endswith(" 99"):
                    _blocked(
                        step,
                        "missing_precondition",
                        "an unresolved object-instance placeholder had no effect",
                    )
                    continue
                previous_location = object_locations.get(explicit)
                if previous_location == "inventory":
                    _blocked(
                        step,
                        "inventory_mismatch",
                        "the same explicit object instance cannot be taken while already held",
                    )
                    continue
                if previous_location and previous_location != location:
                    _blocked(
                        step,
                        "inventory_mismatch",
                        "an explicit object instance can only be retaken from its last predicted location",
                    )
                    continue
                token = explicit
            else:
                token = _located_token(step, location)
                if token is None:
                    counter_key = (obj, location)
                    ordinal = generic_take_count.get(counter_key, 0) + 1
                    generic_take_count[counter_key] = ordinal
                    token = f"{obj}@{location}#{ordinal}"
            inventory.setdefault(obj, []).append(token)
            object_locations[token] = "inventory"
            token_objects[token] = obj
            step["inventory_token"] = token
            _executed(step)
            continue

        if kind == "operate":
            operation = str(step.get("operation") or "").strip().lower()
            appliance_rule = allowed_appliances.get(operation)
            if appliance_rule is None or not appliance_rule.search(location):
                _blocked(
                    step,
                    "invalid_appliance",
                    "clean, heat, and cool must use their corresponding ALFWorld appliance",
                )
                continue
            if operation == "clean":
                token = _held_token(step)
            else:
                token = _located_token(step, location)
                if token is not None and location not in closed_locations:
                    token = None
            if token is None:
                requirement = (
                    "the cleaned object instance must currently be held"
                    if operation == "clean"
                    else "the heated/cooled object must be inside the closed appliance"
                )
                _blocked(
                    step,
                    "inventory_mismatch",
                    requirement,
                )
                continue
            step["inventory_token"] = token
            _executed(step)
            continue

        if kind == "put":
            obj = str(step.get("object") or "").strip().lower()
            token = _held_token(step)
            if token is None:
                _blocked(
                    step,
                    "inventory_mismatch",
                    "the placed object instance must currently be held",
                )
                continue
            inventory[obj].remove(token)
            object_locations[token] = location
            step["inventory_token"] = token
            _executed(step)
            continue

        _executed(step)

    return True, "pass", ""


def _alfworld_find_unused(
    steps: List[Dict[str, Any]],
    used: set,
    predicate,
    *,
    start_idx: int = 0,
) -> Optional[int]:
    for idx in range(max(start_idx, 0), len(steps)):
        if idx in used:
            continue
        if steps[idx].get("executed") is False:
            continue
        if predicate(steps[idx]):
            used.add(idx)
            return idx
    return None


def _alfworld_blocked_or_failure(
    pred_steps: List[Dict[str, Any]],
    default_failure_type: str,
    default_message: str,
) -> Tuple[bool, str, str]:
    """Prefer a known no-op cause when no later recovery satisfied the goal."""
    for step in pred_steps:
        failure_type = str(step.get("execution_failure_type") or "").strip()
        if not failure_type:
            continue
        message = str(step.get("execution_failure_message") or "").strip()
        return _alfworld_safe_failure(
            failure_type,
            pred_steps,
            message or "an exploratory action had no effect and the plan did not recover",
        )
    return _alfworld_safe_failure(default_failure_type, pred_steps, default_message)


def _alfworld_public_target_object(
    instruction: str,
    ref_steps: List[Dict[str, Any]],
    task_type: str = "",
) -> str:
    text = _alfworld_collapse_ws(instruction)
    task_type = (task_type or "").strip().lower()

    patterns: List[str] = []
    if task_type == "pick_two":
        patterns += [
            r"\b(?:gather|pick up|locate|find|move|place|put)\s+(?:two|2)\s+([a-z][a-z0-9_-]*)",
            r"\b(?:two|2)\s+([a-z][a-z0-9_-]*)",
        ]
    if task_type == "examine":
        patterns += [
            r"\b(?:examine|inspect|look at)\s+(?:(?:a|an|the|some)\s+)?([a-z][a-z0-9_-]*)",
            r"\buse\s+(?:the\s+)?[a-z][a-z0-9_-]*(?:\s+\d+)?\s+to\s+"
            r"(?:examine|inspect|look at)\s+(?:(?:a|an|the|some)\s+)?([a-z][a-z0-9_-]*)",
        ]
    patterns += [
        r"\b(?:find|locate|move|place|put|clean|rinse|wash|heat|microwave|warm up|"
        r"cool|chill|refrigerate|gather|pick up)\s+"
        r"(?:(?:two|2|a|an|the|some)\s+)?(?:(?:hot|cold|clean|cool)\s+)?"
        r"([a-z][a-z0-9_-]*)",
    ]
    for pattern in patterns:
        m = re.search(pattern, text)
        if not m:
            continue
        obj = _alfworld_public_object_key(m.group(1))
        if obj and obj not in {"it", "them", "object", "item"}:
            return obj

    # Reference objects are a last-resort parsing hint only. They can never
    # override an object parsed from the public instruction.
    ref_objects = sorted(
        {
            str(s.get("object") or "").strip().lower()
            for s in ref_steps
            if s.get("kind") in ("take", "put", "operate") and s.get("object")
        },
        key=len,
        reverse=True,
    )
    for obj in ref_objects:
        if re.search(rf"\b{re.escape(obj)}(?:s)?\b", text):
            return _alfworld_public_object_key(obj)
    return ""


def _alfworld_public_destination(
    instruction: str,
    ref_steps: List[Dict[str, Any]],
    target_object: str,
) -> str:
    text = _alfworld_collapse_ws(instruction)
    ref_destinations = []
    for step in ref_steps:
        if step.get("kind") != "put":
            continue
        if target_object and not _alfworld_objects_match(step.get("object", ""), target_object):
            continue
        location = str(step.get("location") or "").strip().lower()
        if location:
            ref_destinations.append(location)
    for location in reversed(ref_destinations):
        if re.search(rf"\b{re.escape(location)}\b", text):
            return location

    matches = re.findall(
        r"(?:in/on|into|onto|on|in|to)\s+(?:the\s+)?([a-z][a-z0-9_-]*(?:\s+\d+)?)",
        text,
    )
    return matches[-1].strip().lower() if matches else ""


def _alfworld_public_use_target(
    instruction: str,
    ref_steps: List[Dict[str, Any]],
) -> str:
    text = _alfworld_collapse_ws(instruction)
    for step in ref_steps:
        if step.get("kind") != "use":
            continue
        location = str(step.get("location") or "").strip().lower()
        if location and re.search(rf"\b{re.escape(location)}\b", text):
            return location
    patterns = (
        r"\buse\s+(?:the\s+)?([a-z][a-z0-9_-]*(?:\s+\d+)?)\s+to\s+"
        r"(?:examine|inspect|look at)\b",
        r"\b(?:under|with|using)\s+(?:the\s+)?([a-z][a-z0-9_-]*(?:\s+\d+)?)",
    )
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            return m.group(1).strip().lower()
    return ""


def _alfworld_validate_public_plan(
    pred_steps: List[Dict[str, Any]],
    ref_steps: List[Dict[str, Any]],
    problem: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str, str]:
    """Judge an open-loop plan using only public goal structure.

    The initial ALFWorld observation lists visible receptacles but usually does
    not expose the target object's hidden source.  Requiring the model to match
    the expert trajectory's exact source turns the benchmark into hidden-state
    guessing.  This judge therefore checks the public task structure: acquire
    the required object type, satisfy operation/use phases, and deliver it to
    the public destination.  The predicted source may differ from the expert
    source, but it must have coherent navigation/open preconditions.

    This is still a structural trajectory benchmark, not a replacement for a
    real step-by-step ALFWorld simulator.
    """
    problem = problem or {}
    instruction = str(problem.get("instruction") or problem.get("prompt") or "")
    task_type = str(problem.get("task_type") or (problem.get("meta") or {}).get("task_type") or "").strip().lower()
    target_object = _alfworld_public_target_object(instruction, ref_steps, task_type=task_type)
    take_count = 2 if task_type == "pick_two" else 1
    required_operation = {
        "clean_and_place": "clean",
        "heat_and_place": "heat",
        "cool_and_place": "cool",
    }.get(task_type, "")
    requires_delivery = task_type != "examine"
    destination = _alfworld_public_destination(instruction, ref_steps, target_object) if requires_delivery else ""
    use_target = _alfworld_public_use_target(instruction, ref_steps) if task_type == "examine" else ""

    executable, failure_type, trace = _alfworld_validate_execution_state(
        pred_steps,
        task_type=task_type,
        use_target=use_target,
    )
    if not executable:
        return executable, failure_type, trace

    if not target_object:
        return _alfworld_safe_failure(
            "judge_error", pred_steps, "public task instruction has no parseable target object"
        )
    if requires_delivery and not destination:
        return _alfworld_safe_failure(
            "judge_error", pred_steps, "public task instruction has no parseable destination"
        )

    used_takes: set = set()
    take_indices: List[int] = []
    take_search_start = 0
    for _ in range(take_count):
        idx = _alfworld_find_unused(
            pred_steps,
            used_takes,
            lambda s, obj=target_object: (
                s.get("kind") == "take" and _alfworld_objects_match(s.get("object", ""), obj)
            ),
            start_idx=take_search_start,
        )
        if idx is None:
            return _alfworld_blocked_or_failure(
                pred_steps, "goal_mismatch", "a required object-acquisition phase is missing"
            )
        take_search_start = idx + 1
        take_indices.append(idx)
        source = pred_steps[idx].get("location", "")
        if not source or not _alfworld_has_location_action_before(
            pred_steps, end_idx=idx, kind="go", location=source
        ):
            return _alfworld_safe_failure(
                "missing_precondition",
                pred_steps,
                "navigate to the predicted source before taking an object",
            )
        if _alfworld_location_requires_open(source) and not _alfworld_has_location_action_before(
            pred_steps, end_idx=idx, kind="open", location=source
        ):
            return _alfworld_safe_failure(
                "missing_precondition",
                pred_steps,
                "open the predicted container before taking an object from it",
            )

    phase_start = max(take_indices) + 1 if take_indices else 0
    operation_indices: List[int] = []
    if required_operation:
        used_operations: set = set()
        idx = _alfworld_find_unused(
            pred_steps,
            used_operations,
            lambda s, op=required_operation, obj=target_object: (
                s.get("kind") == "operate"
                and s.get("operation") == op
                and _alfworld_objects_match(s.get("object", ""), obj)
            ),
            start_idx=phase_start,
        )
        if idx is None:
            return _alfworld_blocked_or_failure(
                pred_steps,
                "goal_mismatch",
                "the required clean/heat/cool phase is missing or misplaced",
            )
        operation_indices.append(idx)
        tool = pred_steps[idx].get("location", "")
        if not tool or not _alfworld_has_location_action_before(
            pred_steps, end_idx=idx, kind="go", location=tool
        ):
            return _alfworld_safe_failure(
                "missing_precondition", pred_steps, "navigate to the predicted appliance before operating"
            )

    put_indices: List[int] = []
    delivery_start = max(take_indices + operation_indices, default=-1) + 1
    used_puts: set = set()
    for delivery_ordinal in range(take_count if requires_delivery else 0):
        # pick_two plans may legitimately interleave take/put pairs. Match the
        # nth delivery after the nth acquisition instead of requiring both
        # acquisitions to precede both deliveries.
        put_search_start = (
            take_indices[delivery_ordinal] + 1
            if take_count > 1 and not operation_indices
            else delivery_start
        )
        idx = _alfworld_find_unused(
            pred_steps,
            used_puts,
            lambda s, obj=target_object, destination=destination: (
                s.get("kind") == "put"
                and _alfworld_objects_match(s.get("object", ""), obj)
                and s.get("location") == destination
            ),
            start_idx=put_search_start,
        )
        if idx is None:
            return _alfworld_blocked_or_failure(
                pred_steps,
                "goal_mismatch",
                "the final delivery does not satisfy the public task instruction",
            )
        put_indices.append(idx)
        delivery_start = idx + 1
        if not _alfworld_has_location_action_before(
            pred_steps, end_idx=idx, kind="go", location=destination
        ):
            return _alfworld_safe_failure(
                "missing_precondition", pred_steps, "navigate to the destination before placing an object"
            )
        if _alfworld_location_requires_open(destination) and not _alfworld_has_location_action_before(
            pred_steps, end_idx=idx, kind="open", location=destination
        ):
            return _alfworld_safe_failure(
                "missing_precondition", pred_steps, "open the destination container before placing an object"
            )

    if take_count > 1:
        acquisition_tokens = {
            str(pred_steps[idx].get("inventory_token") or "") for idx in take_indices
        }
        delivery_tokens = {
            str(pred_steps[idx].get("inventory_token") or "") for idx in put_indices
        }
        acquisition_tokens.discard("")
        delivery_tokens.discard("")
        if len(acquisition_tokens) < take_count or len(delivery_tokens) < take_count:
            return _alfworld_safe_failure(
                "inventory_mismatch",
                pred_steps,
                "pick_two requires two distinct acquired and delivered object instances",
            )

    if required_operation and operation_indices and put_indices and take_indices:
        lifecycle_tokens = {
            str(pred_steps[take_indices[0]].get("inventory_token") or ""),
            str(pred_steps[operation_indices[0]].get("inventory_token") or ""),
            str(pred_steps[put_indices[-1]].get("inventory_token") or ""),
        }
        lifecycle_tokens.discard("")
        if len(lifecycle_tokens) != 1:
            return _alfworld_safe_failure(
                "inventory_mismatch",
                pred_steps,
                "the acquired, operated, and finally delivered object must be the same instance",
            )

    if task_type == "examine":
        used_uses: set = set()
        use_start = max(take_indices) + 1 if take_indices else 0
        idx = _alfworld_find_unused(
            pred_steps,
            used_uses,
            lambda s, target_loc=use_target, obj=target_object: (
                s.get("kind") == "use"
                and (not target_loc or _alfworld_objects_match(s.get("location", ""), target_loc))
                and obj in (s.get("held_object_types") or [])
            ),
            start_idx=use_start,
        )
        if idx is None:
            return _alfworld_blocked_or_failure(
                pred_steps,
                "goal_mismatch",
                "the required public use/examine phase is missing",
            )

    return True, "pass", ""


def _alfworld_validate_dataset_grounding(
    pred_steps: List[Dict[str, Any]],
    ref_steps: List[Dict[str, Any]],
    problem: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str, str]:
    """Validate structure plus take-source evidence from a successful dataset trace.

    This is deliberately weaker than simulator execution: a stored successful
    trajectory proves that its take source is valid, but it may not enumerate
    every alternative valid source.  The mode therefore reports a conservative
    recorded-source-grounded metric and never reveals the recorded source in
    model-visible feedback.
    """
    passed, failure_type, trace = _alfworld_validate_public_plan(
        pred_steps, ref_steps, problem=problem
    )
    if not passed:
        return passed, failure_type, trace

    problem = problem or {}
    meta = problem.get("meta") if isinstance(problem.get("meta"), dict) else {}
    outcome = str(meta.get("trajectory_outcome") or "").strip().lower()
    if outcome != "success":
        return _alfworld_safe_failure(
            "judge_error",
            pred_steps,
            "dataset-grounded evaluation requires a successful source trajectory",
        )

    instruction = str(problem.get("instruction") or problem.get("prompt") or "")
    task_type = str(problem.get("task_type") or meta.get("task_type") or "").strip().lower()
    target_object = _alfworld_public_target_object(instruction, ref_steps, task_type=task_type)
    required_takes = 2 if task_type == "pick_two" else 1

    recorded_sources = [
        str(step.get("location") or "").strip().lower()
        for step in ref_steps
        if step.get("kind") == "take"
        and _alfworld_objects_match(step.get("object", ""), target_object)
        and str(step.get("location") or "").strip()
    ]
    if len(recorded_sources) < required_takes:
        return _alfworld_safe_failure(
            "judge_error",
            pred_steps,
            "successful source trajectory has insufficient take-source evidence",
        )

    predicted_sources = [
        str(step.get("location") or "").strip().lower()
        for step in pred_steps
        if step.get("kind") == "take"
        and _alfworld_objects_match(step.get("object", ""), target_object)
    ][:required_takes]

    remaining = list(recorded_sources)
    for source in predicted_sources:
        if source not in remaining:
            return _alfworld_safe_failure(
                "grounding_mismatch",
                pred_steps,
                "the predicted take source is not supported by the stored successful environment trajectory",
            )
        remaining.remove(source)

    if len(predicted_sources) < required_takes:
        return _alfworld_safe_failure(
            "goal_mismatch", pred_steps, "a required grounded object-acquisition phase is missing"
        )
    return True, "pass", ""


def _alfworld_validate_structural_plan(
    pred_steps: List[Dict[str, Any]],
    ref_steps: List[Dict[str, Any]],
) -> Tuple[bool, str, str]:
    invalid = next((s for s in pred_steps if s.get("kind") == "invalid"), None)
    mismatch_idx, pred_next, ref_next = _alfworld_first_mismatch(pred_steps, ref_steps)
    if invalid:
        return (
            False,
            "invalid_action",
            f"invalid_action: pred='{invalid.get('raw', '')}' | allowed_verbs=go/open/close/examine/take/put/clean/heat/cool/use | "
            f"matched_prefix={mismatch_idx} | expected_next='{ref_next}'",
        )

    goal = _alfworld_required_goal(ref_steps)
    if not goal:
        return False, "step_mismatch", f"step_mismatch@{mismatch_idx}: pred='{pred_next}' | expected='{ref_next}'"

    pred_take, pred_operate, pred_put = _alfworld_goal_debug(pred_steps)
    goal_take = goal.get("take") or {}
    goal_operate = goal.get("operate") or {}
    goal_put = goal.get("put") or {}

    take_idx = _alfworld_find_matching_action(pred_steps, goal.get("take"), start_idx=0)
    if goal.get("take") and take_idx is None:
        return (
            False,
            "goal_mismatch",
            f"goal_mismatch: matched_prefix={mismatch_idx} | required_take='{goal_take.get('canon', '<NONE>')}' | "
            f"pred_take='{pred_take}' | required_operate='{goal_operate.get('canon', '<NONE>')}' | "
            f"pred_operate='{pred_operate}' | required_put='{goal_put.get('canon', '<NONE>')}' | "
            f"pred_put='{pred_put}' | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    if goal.get("need_go_source") and goal.get("take") and not _alfworld_has_location_action_before(
        pred_steps, end_idx=take_idx or 0, kind="go", location=goal["take"]["location"]
    ):
        return (
            False,
            "missing_precondition",
            f"missing_precondition: need='go to {goal['take']['location']}' before '{goal['take']['canon']}' | "
            f"matched_prefix={mismatch_idx} | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    if goal.get("need_open_source") and goal.get("take") and not _alfworld_has_location_action_before(
        pred_steps, end_idx=take_idx or 0, kind="open", location=goal["take"]["location"]
    ):
        return (
            False,
            "missing_precondition",
            f"missing_precondition: need='open {goal['take']['location']}' before '{goal['take']['canon']}' | "
            f"matched_prefix={mismatch_idx} | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    operate_start = (take_idx + 1) if take_idx is not None else 0
    operate_idx = _alfworld_find_matching_action(pred_steps, goal.get("operate"), start_idx=operate_start)
    if goal.get("operate") and operate_idx is None:
        return (
            False,
            "goal_mismatch",
            f"goal_mismatch: matched_prefix={mismatch_idx} | required_operate='{goal_operate.get('canon', '<NONE>')}' | "
            f"pred_operate='{pred_operate}' | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    if goal.get("need_go_operation") and goal.get("operate") and not _alfworld_has_location_action_before(
        pred_steps, end_idx=operate_idx or 0, kind="go", location=goal["operate"]["location"]
    ):
        return (
            False,
            "missing_precondition",
            f"missing_precondition: need='go to {goal['operate']['location']}' before '{goal['operate']['canon']}' | "
            f"matched_prefix={mismatch_idx} | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    put_start = max((x for x in (take_idx, operate_idx) if x is not None), default=-1) + 1
    put_idx = _alfworld_find_matching_action(pred_steps, goal.get("put"), start_idx=put_start)
    if goal.get("put") and put_idx is None:
        return (
            False,
            "goal_mismatch",
            f"goal_mismatch: matched_prefix={mismatch_idx} | required_take='{goal_take.get('canon', '<NONE>')}' | "
            f"pred_take='{pred_take}' | required_operate='{goal_operate.get('canon', '<NONE>')}' | "
            f"pred_operate='{pred_operate}' | required_put='{goal_put.get('canon', '<NONE>')}' | "
            f"pred_put='{pred_put}' | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    ordered = [idx for idx in (take_idx, operate_idx, put_idx) if idx is not None]
    if ordered != sorted(ordered):
        return (
            False,
            "order_mismatch",
            f"order_mismatch: take_idx={take_idx} | operate_idx={operate_idx} | put_idx={put_idx} | "
            f"required_take='{goal_take.get('canon', '<NONE>')}' | required_operate='{goal_operate.get('canon', '<NONE>')}' | "
            f"required_put='{goal_put.get('canon', '<NONE>')}'",
        )

    if goal.get("need_go_dest") and goal.get("put") and not _alfworld_has_location_action_before(
        pred_steps, end_idx=put_idx or 0, kind="go", location=goal["put"]["location"]
    ):
        return (
            False,
            "missing_precondition",
            f"missing_precondition: need='go to {goal['put']['location']}' before '{goal['put']['canon']}' | "
            f"matched_prefix={mismatch_idx} | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    if goal.get("need_open_dest") and goal.get("put") and not _alfworld_has_location_action_before(
        pred_steps, end_idx=put_idx or 0, kind="open", location=goal["put"]["location"]
    ):
        return (
            False,
            "missing_precondition",
            f"missing_precondition: need='open {goal['put']['location']}' before '{goal['put']['canon']}' | "
            f"matched_prefix={mismatch_idx} | expected_next='{ref_next}' | pred_next='{pred_next}'",
        )

    return True, "pass", ""


def run_alfworld(problem: Dict[str, Any], output_text: str) -> Dict[str, Any]:
    """
    Lightweight ALFWorld judge for trajectory-generation experiments.

    This does not launch the full ALFWorld simulator. It judges model-produced
    action sequences against reference_actions plus structural goal constraints.
    """
    start = time.time()
    pred = _alfworld_parse_actions(output_text)
    ref = [str(x) for x in (problem.get("reference_actions") or [])]
    judge_mode = str(
        os.getenv(
            "ALFWORLD_JUDGE_MODE",
            getattr(config, "ALFWORLD_JUDGE_MODE", "public_structural"),
        )
        or "public_structural"
    ).strip().lower()
    elapsed_ms = int((time.time() - start) * 1000)

    if not pred:
        return {
            "passed": False,
            "trace": "parse_error: empty action sequence",
            "failure_type": "parse_error",
            "time_ms": elapsed_ms,
        }

    # The public judge derives the task goal from the public instruction and
    # task_type.  Reference actions are only optional parsing hints there, so a
    # missing expert trajectory must not turn an otherwise judgeable task into
    # a judge error.  The legacy reference judge still requires it.
    if not ref and judge_mode in ("reference", "legacy_reference"):
        return {
            "passed": False,
            "trace": "judge_error: missing reference_actions for task",
            "failure_type": "judge_error",
            "time_ms": elapsed_ms,
        }

    pred_steps = [_alfworld_parse_action_struct(x) for x in pred]
    ref_steps = [_alfworld_parse_action_struct(x) for x in ref]
    pred_n = [x.get("canon", _alfworld_normalize_action(x.get("raw", ""))) for x in pred_steps]
    ref_n = [x.get("canon", _alfworld_normalize_action(x.get("raw", ""))) for x in ref_steps]

    # Exact agreement with a stored trajectory is only meaningful for the
    # legacy reference judge. Synthetic v5 includes unsuccessful trajectories,
    # so public evaluation must always validate the public task goal itself.
    if pred_n == ref_n and judge_mode in ("reference", "legacy_reference"):
        return {
            "passed": True,
            "trace": "",
            "failure_type": "pass",
            "time_ms": elapsed_ms,
        }

    if judge_mode in (
        "public_structural",
        "structural",
        "open_loop",
        "successful_structural",
        "success_public_structural",
        "v5_success_structural",
    ):
        # Public structural correctness must be independent of the recorded
        # demonstration. In particular, failed v5 demonstrations are valid
        # task instances but are neither gold answers nor judge hints.
        structural_pass, failure_type, trace = _alfworld_validate_public_plan(
            pred_steps, [], problem=problem
        )
    elif judge_mode in ("dataset_grounded", "recorded_source_grounded", "grounded"):
        if not ref:
            return {
                "passed": False,
                "trace": "judge_error: dataset-grounded mode requires reference_actions",
                "failure_type": "judge_error",
                "time_ms": elapsed_ms,
            }
        structural_pass, failure_type, trace = _alfworld_validate_dataset_grounding(
            pred_steps, ref_steps, problem=problem
        )
    elif judge_mode in ("reference", "legacy_reference"):
        structural_pass, failure_type, trace = _alfworld_validate_structural_plan(pred_steps, ref_steps)
        safe = sanitize_alfworld_feedback({"failure_type": failure_type, "trace": trace})
        trace = str(safe.get("trace") or "")
    else:
        return {
            "passed": False,
            "trace": f"judge_error: unsupported ALFWORLD_JUDGE_MODE={judge_mode!r}",
            "failure_type": "judge_error",
            "time_ms": elapsed_ms,
        }
    if structural_pass:
        return {
            "passed": True,
            "trace": "",
            "failure_type": "pass",
            "time_ms": elapsed_ms,
        }

    return {
        "passed": False,
        "trace": (trace or "")[:8000],
        "failure_type": failure_type or "step_mismatch",
        "time_ms": elapsed_ms,
    }


def run_problem_for_dataset(dataset: str, problem: Dict[str, Any], output_text: str) -> Dict[str, Any]:
    ds = resolve_dataset(dataset)
    if ds == "humaneval":
        return run_humaneval(problem, output_text)
    if ds == "evalplus":
        return run_evalplus(problem, output_text)
    if ds == "hotpotqa":
        return run_hotpotqa(problem, output_text)
    if ds == "musique":
        return run_musique(problem, output_text)

    return run_alfworld(problem, output_text)
