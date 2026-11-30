# prompt.py
from typing import Any, List, Dict
import config
import re
import json


# ---------------------------
# Base code-generation prompts (HumanEval / EvalPlus)
# ---------------------------
def build_messages(
    problem_prompt: str,
    memory_hint: str,
    dataset: str = None,
    task_type: str = "",
) -> List[Dict[str, str]]:
    ds = (dataset or getattr(config, "DATASET", "humaneval")).strip().lower()

    if ds == "hotpotqa":
        return build_messages_hotpotqa(problem_prompt, memory_hint)

    if ds == "musique":
        return build_messages_musique(problem_prompt, memory_hint)

    if ds == "alfworld":
        return build_messages_alfworld(problem_prompt, memory_hint, task_type=task_type)

    # default: coding tasks (humaneval)
    system = (
        "You are a coding assistant. Output ONLY Python code for the completion part. "
        "Do not include explanations. Preserve the indentation needed for code appended inside the function."
    )
    user = (
        "Complete the following Python function.\n\n"
        f"{problem_prompt}\n\n"
    )
    if memory_hint.strip():
        user += "=== MEMORY HINTS (may help) ===\n" + memory_hint.strip() + "\n\n"
    user += (
        "Return only the code that should be appended after the prompt, including leading indentation. "
        "Do not repeat the function signature. Do not output a top-level return statement; "
        "the first non-empty line should usually start with four spaces."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]



def build_messages_musique(problem_prompt: str, memory_hint: str) -> List[Dict[str, str]]:
    system = (
        "You are a careful multi-hop question answering assistant.\n"
        "Use ONLY the provided context.\n"
        "Think step by step, then end with exactly one answer line:\n"
        "Answer: <short answer phrase>\n"
        "Do not use external knowledge."
    )
    user = f"{problem_prompt.strip()}\n\n"
    if (memory_hint or "").strip():
        user += "=== MEMORY HINTS (may help) ===\n" + memory_hint.strip() + "\n\n"
    user += (
        "Solve the question using the context. "
        "End with 'Answer: <short answer phrase>'."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _infer_alfworld_task_type(problem_prompt: str, task_type: str = "") -> str:
    explicit = (task_type or "").strip().lower()
    if explicit:
        return explicit
    text = str(problem_prompt or "").lower()
    match = re.search(r"task instruction:\s*([^\n]+)", text)
    instruction = match.group(1) if match else text
    if re.search(r"\b(?:two|2)\b", instruction):
        return "pick_two"
    if re.search(r"\b(?:examine|inspect|look at)\b|\buse\b.*\blamp\b", instruction):
        return "examine"
    if re.search(r"\b(?:rinse|wash|clean)\b", instruction):
        return "clean_and_place"
    if re.search(r"\b(?:heat|microwave|warm up)\b", instruction):
        return "heat_and_place"
    if re.search(r"\b(?:cool|chill|refrigerate)\b", instruction):
        return "cool_and_place"
    return "pick_and_place"


def _alfworld_task_semantics(task_type: str) -> List[str]:
    """Describe public success conditions without supplying a solution trace."""
    semantics = {
        "pick_and_place": [
            "TASK SEMANTICS (pick_and_place): the requested object must be acquired and placed in/on the requested destination.",
        ],
        "clean_and_place": [
            "TASK SEMANTICS (clean_and_place): the requested object must be acquired, cleaned with a sinkbasin, and placed in/on the requested destination.",
        ],
        "heat_and_place": [
            "TASK SEMANTICS (heat_and_place): acquire the requested object, put it inside an open microwave, close the microwave, heat the contained object, reopen the microwave, retrieve the same object, and place it in/on the requested destination.",
        ],
        "cool_and_place": [
            "TASK SEMANTICS (cool_and_place): acquire the requested object, put it inside an open fridge, close the fridge, cool the contained object, reopen the fridge, retrieve the same object, and place it in/on the requested destination.",
        ],
        "examine": [
            "TASK SEMANTICS (examine): the requested object must be acquired and examined using the lamp named by the task; lamps are activated with the canonical 'use <lamp>' action.",
        ],
        "pick_two": [
            "TASK SEMANTICS (pick_two): two distinct instances of the requested object must each be acquired and placed in/on the requested destination.",
        ],
    }
    return semantics.get((task_type or "").strip().lower(), [])


def _alfworld_action_rules(*, include_memory_rule: bool = True, task_type: str = "") -> str:
    rules = [
        "ALLOWED ACTION TEMPLATES:",
        "- go to <receptacle>",
        "- open <container>",
        "- close <container>",
        "- examine <receptacle>",
        "- take <object> from <receptacle>",
        "- put <object> in/on <receptacle>",
        "- clean <object> with <sinkbasin>",
        "- heat <object> with <microwave>",
        "- cool <object> with <fridge>",
        "- use <object-or-receptacle>",
        "",
        "TRAJECTORY RULES:",
        "- Output only actions, one per line.",
        "- Use exact object and receptacle names from the current task or observation when they are available.",
        "- If an object id is not explicitly known, use the plain object name and do not invent a number.",
        "- Go to a receptacle before examining, opening, taking from, putting into/on, or operating with it.",
        "- Open drawers, cabinets, fridges, microwaves, and safes before taking from or putting into them when required.",
        "- The initial observation may list receptacles without revealing the object's location. If its location is unknown, represent the search with legal go/examine/open actions; do not assume a hidden location.",
        "- Before each take, put, clean, heat, or cool action, verify that the trajectory has navigated to the relevant source, destination, or appliance.",
        "- For examine tasks, invoke the lamp category named by the task with 'use <lamp>'; another numbered instance of the same lamp category is valid, and the lamp may be a use target without being listed as a navigable receptacle.",
        "- Search does not move the agent back to an earlier receptacle. If the chosen source was visited earlier, navigate to it again before taking the object.",
        "- Satisfy navigation and open-container preconditions independently for each interaction; state established for one receptacle does not apply to another.",
        "- Prefer the canonical verbs above. Avoid variants such as 'look around', 'pick up', 'place', or 'navigate to'.",
    ]
    task_semantics = _alfworld_task_semantics(task_type)
    if task_semantics:
        rules += ["", *task_semantics]
    if include_memory_rule:
        rules += [
            "",
            "MEMORY SAFETY:",
            "- If memory hints or past cases are provided, use them only as abstract planning patterns.",
            "- Never copy a source receptacle or next-search location from memory hints unless it is explicitly supported by the current task.",
            "- If a memory hint conflicts with the current task, trust the current task and keep searching.",
        ]
    return "\n".join(rules)


def _alfworld_memory_usage_guide() -> str:
    return (
        "HOW TO USE MEMORY HINTS IN ALFWORLD:\n"
        "- Treat memory hints as planning guidance, not as facts about the current room.\n"
        "- 'golden' shows a successful trajectory pattern to imitate at the phase level.\n"
        "- 'warning' shows an error pattern to avoid.\n"
        "- 'warning+fix' shows how a wrong search/take/operation/put prefix was repaired.\n"
        "- Use memory to choose phase order, search order, and required open/operate/put structure.\n"
        "- Never copy literal receptacle names from memory unless the current task explicitly supports them.\n"
    )


_ALFWORLD_ORACLE_MARKERS = (
    "required_take",
    "required_operate",
    "required_put",
    "expected_next",
    "matched_prefix",
    "need=",
)


def _alfworld_safe_model_feedback(feedback: dict) -> tuple:
    """Defense-in-depth: never put reference-action details in a prompt."""
    failure_type = str((feedback or {}).get("failure_type") or "unknown")
    trace = str((feedback or {}).get("trace") or "")[:3000]
    if any(marker in trace.lower() for marker in _ALFWORLD_ORACLE_MARKERS):
        trace = (
            "The previous trajectory did not satisfy the task. Replan using "
            "only the public instruction, observations, and predicted actions."
        )
    return failure_type, trace


def _alfworld_safe_memory_hint(memory_hint: str) -> str:
    lines = []
    for line in str(memory_hint or "").splitlines():
        if any(marker in line.lower() for marker in _ALFWORLD_ORACLE_MARKERS):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _alfworld_revision_rules(task_type: str = "") -> str:
    text = (
        "REVISION STRATEGY:\n"
        "- Use judge feedback only as a public structural constraint; it does not validate a hidden object location or an expert-action prefix.\n"
        "- Replan the remaining suffix globally; do not only patch the first wrong step.\n"
        "- For a missing navigation precondition, insert an explicit go action immediately before that interaction and re-audit every later phase.\n"
        "- Recheck the navigation and open-container preconditions independently for every interaction.\n"
        "- Keep the trajectory coherent through search, take, optional operation/use, and final placement."
    )
    task_semantics = _alfworld_task_semantics(task_type)
    if task_semantics:
        text += "\n" + "\n".join(f"- {rule}" for rule in task_semantics)
    return text


def build_messages_alfworld(
    problem_prompt: str,
    memory_hint: str,
    task_type: str = "",
) -> List[Dict[str, str]]:
    task_type = _infer_alfworld_task_type(problem_prompt, task_type)
    memory_hint = _alfworld_safe_memory_hint(memory_hint)
    has_memory_hint = bool((memory_hint or "").strip())
    system = (
        "You are planning a complete open-loop action trajectory for an ALFWorld household task.\n"
        "No intermediate environment observations will be provided while you generate this trajectory.\n"
        "Return ONLY a newline-separated action sequence.\n"
        "No explanations, no markdown, no extra commentary.\n\n"
        f"{_alfworld_action_rules(include_memory_rule=has_memory_hint, task_type=task_type)}"
    )
    user = f"{problem_prompt.strip()}\n\n"
    if has_memory_hint:
        user += _alfworld_memory_usage_guide() + "\n"
        user += "=== MEMORY HINTS (may help) ===\n" + memory_hint.strip() + "\n\n"
    user += "Generate the complete action trajectory now.\n"
    if has_memory_hint:
        user += (
            "Internally decide the phase structure before writing actions: "
            "source-search -> take -> optional clean/heat/cool/use -> destination-delivery.\n"
        )
    user += (
        "If the source is uncertain, search candidate receptacles first and never jump straight to a guessed take location.\n"
        "Each line must be exactly one action using the canonical action templates."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

# ---------------------------
# HotpotQA prompts
# ---------------------------
def build_messages_hotpotqa(problem_prompt: str, memory_hint: str) -> List[Dict[str, str]]:
    system = (
        "You are a careful multi-hop question answering system.\n"
        "You MUST answer the question using ONLY the provided context.\n"
        "Do NOT use any external knowledge.\n\n"

        "Output format (STRICT — MUST FOLLOW EXACTLY):\n"
        "Final Answer: <answer>\n"
        "Supporting Facts: TitleA[i], TitleB[j]\n\n"

        "CRITICAL RULES FOR SUPPORTING FACTS:\n"
        "- Each supporting fact MUST be in the form: WikipediaTitle[sentence_index]\n"
        "- Use ONLY Wikipedia titles that appear in the provided context headers\n"
        "- Use ONLY sentence indices that appear in the context\n"
        "- Do NOT output sentence text\n"
        "- Do NOT output '[i] sentence' or any natural language explanation\n"
        "- Do NOT add brackets around the whole list\n"
        "- Separate multiple facts with commas\n\n"

        "Examples (CORRECT):\n"
        "Supporting Facts: Annie Morton[0], Terry Richardson[0]\n\n"
        "Examples (INCORRECT — DO NOT DO THIS):\n"
        "Supporting Facts: [0] Annie Morton was born in...\n"
        "Supporting Facts: <Annie Morton[0], Terry Richardson[0]>\n"
        "Supporting Facts: Annie Morton - sentence 0\n\n"

        "Even if you are unsure, still output BOTH lines following the format exactly."
    )

    user = f"{problem_prompt.strip()}\n\n"

    if (memory_hint or "").strip():
        user += "=== MEMORY HINTS (may help) ===\n" + memory_hint.strip() + "\n\n"

    user += (
        "Answer the question following the required output format.\n"
        "Remember: use ONLY the given context."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------
# Reflexion / Reflection
# ---------------------------
def build_reflection_messages(problem_prompt: str, code: str, feedback: dict, dataset: str = None):
    ds = (dataset or getattr(config, "DATASET", "humaneval")).strip().lower()

    if ds == "hotpotqa":
        return build_reflection_messages_hotpotqa(problem_prompt, code, feedback)
    if ds == "musique":
        return build_reflection_messages_musique(problem_prompt, code, feedback)
    if ds == "alfworld":
        return build_reflection_messages_alfworld(problem_prompt, code, feedback)

    system = (
        "You are an expert at debugging code generation failures. "
        "Write a concise reflection to help fix the solution on the next attempt."
    )

    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The function prompt\n"
        "2) The model's attempted completion\n"
        "3) Test feedback\n\n"
        "Write a reflection with:\n"
        "- What went wrong\n"
        "- What to change next attempt\n"
        "Do NOT include code.\n\n"
        f"=== FUNCTION PROMPT ===\n{problem_prompt}\n\n"
        f"=== ATTEMPTED COMPLETION ===\n{code}\n\n"
        f"=== TEST FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]




def build_reflection_messages_hotpotqa(problem_prompt: str, attempt_text: str, feedback: dict):
    system = (
        "You are an expert at analyzing multi-hop question answering failures.\n"
        "Focus on evidence selection, reasoning hops, and answer extraction."
    )
    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The question and context\n"
        "2) The model's attempted answer\n"
        "3) Judge feedback\n\n"
        "Write a concise reflection covering:\n"
        "- Which supporting facts were missing or incorrect\n"
        "- Whether the reasoning hops were incomplete or wrong\n"
        "- How to fix the reasoning next attempt\n\n"
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
        f"=== ATTEMPTED ANSWER ===\n{attempt_text}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_reflection_messages_musique(problem_prompt: str, attempt_text: str, feedback: dict):
    system = (
        "You are an expert at analyzing multi-hop QA failures.\n"
        "Focus on missing hops, wrong evidence, and answer extraction."
    )
    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"
    user = (
        "You will be given:\n"
        "1) The question and context\n"
        "2) The model's attempted reasoning and answer\n"
        "3) Judge feedback\n\n"
        "Write a concise reflection covering:\n"
        "- Which reasoning hop failed or was missing\n"
        "- Which context evidence should be used\n"
        "- How to produce the final short answer next time\n"
        "Do NOT output a new answer.\n\n"
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
        f"=== ATTEMPTED OUTPUT ===\n{attempt_text}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_reflection_messages_alfworld(problem_prompt: str, attempt_text: str, feedback: dict):
    system = (
        "You are an expert at diagnosing ALFWorld trajectory failures.\n"
        "Focus on global replanning, action grammar, preconditions, and task-level constraints."
    )
    failure_type, trace = _alfworld_safe_model_feedback(feedback)
    user = (
        "You will be given:\n"
        "1) Task instruction and initial observation\n"
        "2) Attempted action trajectory\n"
        "3) Judge feedback\n\n"
        "Write a concise diagnostic with exactly these headings:\n"
        "Validated Prefix:\n"
        "Global Failure:\n"
        "Goal Constraints:\n"
        "Rewrite Plan:\n"
        "Action Grammar Reminder:\n\n"
        "Do not output a new trajectory.\n\n"
        f"=== TASK ===\n{problem_prompt}\n\n"
        f"=== ATTEMPTED TRAJECTORY ===\n{attempt_text}\n\n"
        f"=== FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------
# SE-Agent-Lite operators (revision / recombine)
# ---------------------------
def build_se_revision_messages(problem_prompt: str, code: str, feedback: dict, dataset: str = None) -> List[Dict[str, str]]:
    ds = (dataset or getattr(config, "DATASET", "humaneval")).strip().lower()

    if ds == "hotpotqa":
        return build_se_revision_messages_hotpotqa(problem_prompt, code, feedback)
    if ds == "musique":
        return build_se_revision_messages_musique(problem_prompt, code, feedback)
    if ds == "alfworld":
        return build_se_revision_messages_alfworld(problem_prompt, code, feedback)

    system = (
        "You are an expert Python engineer and debugger. "
        "Given a failed attempted completion and test feedback, identify the failure cause and "
        "REWRITE the entire solution. Output ONLY the corrected Python code completion (no explanation)."
    )

    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The function prompt\n"
        "2) A failed attempted completion\n"
        "3) Test feedback\n\n"
        "Task: First, briefly state the failure cause in ONE sentence prefixed with 'CAUSE:'. "
        "Then output ONLY the corrected Python code completion.\n\n"
        f"=== FUNCTION PROMPT ===\n{problem_prompt}\n\n"
        f"=== FAILED COMPLETION ===\n{code}\n\n"
        f"=== TEST FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]




def build_se_revision_messages_hotpotqa(problem_prompt: str, code: str, feedback: dict) -> List[Dict[str, str]]:
    """
    SE revision operator for HotpotQA.
    Must still output the same 2-line format to keep runner/retriever parsing stable.
    """
    system = (
        "You are revising a failed multi-hop QA attempt.\n"
        "You MUST use ONLY the provided context.\n"
        "Do NOT use any external knowledge.\n\n"
        "OUTPUT FORMAT (STRICT — EXACTLY TWO LINES, NOTHING ELSE):\n"
        "Final Answer: <answer>\n"
        "Supporting Facts: TitleA[i], TitleB[j]\n\n"
        "CRITICAL RULES FOR SUPPORTING FACTS:\n"
        "- Each item MUST be exactly: WikipediaTitle[sentence_index]\n"
        "- WikipediaTitle MUST be one of the titles that appear in the provided context headers.\n"
        "- sentence_index MUST be the sentence id from the provided context.\n"
        "- Separate multiple items with commas.\n"
        "- Do NOT output sentence text.\n"
        "- Do NOT output the pattern '[i] sentence ...' (this is INVALID).\n\n"
        "Fix the answer and/or supporting facts based on the failure feedback."
    )

    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The question and context\n"
        "2) A previous attempt output\n"
        "3) Judge feedback\n\n"
        "Task:\n"
        "- Produce a corrected final answer.\n"
        "- Provide correct supporting facts in the required format.\n\n"
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
        f"=== PREVIOUS OUTPUT ===\n{code}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_se_revision_messages_musique(problem_prompt: str, code: str, feedback: dict) -> List[Dict[str, str]]:
    system = (
        "You are revising a failed multi-hop QA attempt.\n"
        "You MUST use ONLY the provided context.\n"
        "Do NOT use external knowledge.\n\n"
        "OUTPUT FORMAT:\n"
        "Reasoning: <step-by-step analysis>\n"
        "Answer: <short answer phrase>\n\n"
        "Fix the reasoning and final answer based on the failure feedback."
    )
    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"
    user = (
        "You will be given:\n"
        "1) The question and context\n"
        "2) A previous attempt output\n"
        "3) Judge feedback\n\n"
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
        f"=== PREVIOUS OUTPUT ===\n{code}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_se_revision_messages_alfworld(problem_prompt: str, attempt_text: str, feedback: dict) -> List[Dict[str, str]]:
    task_type = _infer_alfworld_task_type(problem_prompt)
    system = (
        "You are revising a failed ALFWorld action trajectory.\n"
        "Return ONLY the corrected newline-separated action sequence.\n"
        "No cause line, no explanations, no markdown.\n\n"
        f"{_alfworld_action_rules(include_memory_rule=True, task_type=task_type)}\n\n"
        f"{_alfworld_revision_rules(task_type)}"
    )
    failure_type, trace = _alfworld_safe_model_feedback(feedback)
    user = (
        "You will be given:\n"
        "1) Task instruction and initial observation\n"
        "2) A failed trajectory\n"
        "3) Judge feedback\n\n"
        f"=== TASK ===\n{problem_prompt}\n\n"
        f"=== FAILED TRAJECTORY ===\n{attempt_text}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n\n"
        "Rewrite the entire trajectory. Output only actions, one per line."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_se_recombine_messages(problem_prompt: str, code_a: str, code_b: str, feedback: dict, dataset: str = None) -> List[Dict[str, str]]:
    ds = (dataset or getattr(config, "DATASET", "humaneval")).strip().lower()

    if ds == "hotpotqa":
        return build_se_recombine_messages_hotpotqa(problem_prompt, code_a, code_b, feedback)
    if ds == "musique":
        return build_se_recombine_messages_musique(problem_prompt, [code_a, code_b], feedback)
    if ds == "alfworld":
        return build_se_recombine_messages_alfworld(problem_prompt, code_a, code_b, feedback)

    system = (
        "You are an expert Python engineer. "
        "You will be given two candidate solutions for the same function and failure feedback from a prior attempt. "
        "Combine them by keeping correct substructures and fixing incorrect parts. "
        "Output ONLY the final Python code completion (no explanation)."
    )

    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The function prompt\n"
        "2) Candidate solution A\n"
        "3) Candidate solution B\n"
        "4) Test feedback from a prior failure\n\n"
        "Task: Output ONLY the best final Python code completion.\n\n"
        f"=== FUNCTION PROMPT ===\n{problem_prompt}\n\n"
        f"=== CANDIDATE A ===\n{code_a}\n\n"
        f"=== CANDIDATE B ===\n{code_b}\n\n"
        f"=== TEST FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]




def build_se_recombine_messages_musique(
    problem_prompt: str,
    candidates: List[str],
    feedback: dict,
) -> List[Dict[str, str]]:
    system = (
        "You are an expert reasoning assistant for multi-hop QA.\n"
        "Synthesize the best reasoning path from multiple candidates.\n"
        "Use ONLY the provided context.\n\n"
        "OUTPUT FORMAT:\n"
        "Reasoning: <step-by-step analysis>\n"
        "Answer: <short answer phrase>"
    )
    trace = (feedback.get("trace") or "")[:3000] if isinstance(feedback, dict) else str(feedback or "")[:3000]
    failure_type = feedback.get("failure_type") if isinstance(feedback, dict) else "unknown"

    user = f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
    user += "=== CANDIDATE OUTPUTS ===\n"
    for i, cand in enumerate(candidates):
        user += f"--- Candidate {i + 1} ---\n{cand}\n\n"
    user += (
        f"=== JUDGE FEEDBACK ===\n{failure_type or 'unknown'}\n{trace}\n\n"
        "Combine correct evidence and reasoning from the candidates. "
        "Resolve conflicts and provide the final answer in the required format."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_se_recombine_messages_alfworld(problem_prompt: str, a: str, b: str, feedback: dict) -> List[Dict[str, str]]:
    task_type = _infer_alfworld_task_type(problem_prompt)
    system = (
        "You are combining two ALFWorld action trajectories after a failed attempt.\n"
        "Return ONLY one corrected newline-separated action sequence.\n"
        "No explanations, no markdown.\n\n"
        f"{_alfworld_action_rules(include_memory_rule=True, task_type=task_type)}\n\n"
        f"{_alfworld_revision_rules(task_type)}"
    )
    failure_type, trace = _alfworld_safe_model_feedback(feedback)
    user = (
        f"=== TASK ===\n{problem_prompt}\n\n"
        f"=== CANDIDATE TRAJECTORY A ===\n{a}\n\n"
        f"=== CANDIDATE TRAJECTORY B ===\n{b}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n\n"
        "Combine the useful prefixes/suffixes and output a complete valid trajectory."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------
# Strong revision operator (Ours-Online)
# ---------------------------
def build_strong_revision_messages(problem_prompt: str, memory_hint: str, code: str, feedback: dict, dataset: str = None):
    ds = (dataset or getattr(config, "DATASET", "humaneval")).strip().lower()

    if ds == "hotpotqa":
        return build_strong_revision_messages_hotpotqa(problem_prompt, memory_hint, code, feedback)
    if ds == "musique":
        return build_strong_revision_messages_musique(problem_prompt, memory_hint, code, feedback)
    if ds == "alfworld":
        return build_strong_revision_messages_alfworld(problem_prompt, memory_hint, code, feedback)

    system = (
        "You are an expert Python coding assistant. "
        "Given a failed attempt, optional memory hints, and test feedback, "
        "rewrite the ENTIRE solution. "
        "Output ONLY Python code for the completion part. Do not include explanations."
    )

    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The function prompt\n"
        "2) Optional memory hints (may include fixes/diffs from other tasks)\n"
        "3) A failed attempted completion\n"
        "4) Test feedback\n\n"
        "Task:\n"
        "- Use the memory hints ONLY if they are relevant.\n"
        "- Identify the most likely failure reason.\n"
        "- Then rewrite the ENTIRE solution as a correct Python completion.\n\n"
        "Important: Output ONLY the Python code completion.\n\n"
        f"=== FUNCTION PROMPT ===\n{problem_prompt}\n\n"
    )
    if (memory_hint or "").strip():
        user += f"=== MEMORY HINTS ===\n{memory_hint.strip()}\n\n"
    user += (
        f"=== FAILED ATTEMPTED COMPLETION ===\n{code}\n\n"
        f"=== TEST FEEDBACK ===\n{failure_type}\n{trace}\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]




def build_strong_revision_messages_hotpotqa(
    problem_prompt: str,
    memory_hint: str = "",
    code: str = None,
    feedback: dict = None,
) -> List[Dict[str, str]]:
    """
    Strong revision operator (more forceful) for HotpotQA.
    Still enforce exact 2-line format.
    """
    if feedback is None:
        feedback = code if isinstance(code, dict) else {}
        code = memory_hint
        memory_hint = ""

    system = (
        "You are a strict QA corrector.\n"
        "You MUST use ONLY the provided context.\n"
        "Do NOT use any external knowledge.\n\n"
        "OUTPUT FORMAT (STRICT — EXACTLY TWO LINES, NOTHING ELSE):\n"
        "Final Answer: <answer>\n"
        "Supporting Facts: TitleA[i], TitleB[j]\n\n"
        "CRITICAL RULES FOR SUPPORTING FACTS:\n"
        "- Each item MUST be exactly: WikipediaTitle[sentence_index]\n"
        "- WikipediaTitle MUST be one of the titles that appear in the provided context headers.\n"
        "- sentence_index MUST be the sentence id from the provided context.\n"
        "- Separate multiple items with commas.\n"
        "- Do NOT output sentence text.\n"
        "- Do NOT output the pattern '[i] sentence ...' (this is INVALID).\n\n"
        "Return only the corrected output. No explanations."
    )

    feedback = feedback or {}
    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    hint_section = ""
    if (memory_hint or "").strip():
        hint_section = f"=== MEMORY HINTS ===\n{memory_hint.strip()}\n\n"

    user = (
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
        f"{hint_section}"
        f"=== PREVIOUS OUTPUT ===\n{code}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_strong_revision_messages_musique(problem_prompt: str, memory_hint: str, code: str, feedback: dict) -> List[Dict[str, str]]:
    system = (
        "You are an expert reasoning assistant for multi-hop QA.\n"
        "Rewrite the entire failed attempt correctly.\n"
        "Use ONLY the provided context and pay attention to memory hints.\n\n"
        "OUTPUT FORMAT:\n"
        "Reasoning: <step-by-step analysis>\n"
        "Answer: <short answer phrase>"
    )
    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The question and context\n"
        "2) Optional memory hints\n"
        "3) A failed attempt\n"
        "4) Judge feedback\n\n"
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
    )
    if (memory_hint or "").strip():
        user += f"=== MEMORY HINTS ===\n{memory_hint.strip()}\n\n"
    user += (
        f"=== FAILED ATTEMPT ===\n{code}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_strong_revision_messages_alfworld(problem_prompt: str, memory_hint: str, code: str, feedback: dict) -> List[Dict[str, str]]:
    task_type = _infer_alfworld_task_type(problem_prompt)
    system = (
        "You are a strict ALFWorld trajectory corrector.\n"
        "Return ONLY the corrected newline-separated action sequence.\n"
        "No explanations, no markdown, no labels.\n\n"
        f"{_alfworld_action_rules(include_memory_rule=True, task_type=task_type)}\n\n"
        f"{_alfworld_revision_rules(task_type)}"
    )
    memory_hint = _alfworld_safe_memory_hint(memory_hint)
    failure_type, trace = _alfworld_safe_model_feedback(feedback)
    user = f"=== TASK ===\n{problem_prompt}\n\n"
    if (memory_hint or "").strip():
        user += _alfworld_memory_usage_guide() + "\n"
        user += f"=== MEMORY HINTS ===\n{memory_hint.strip()}\n\n"
    user += (
        f"=== FAILED TRAJECTORY ===\n{code}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n\n"
        "Rewrite the entire trajectory from the start. Preserve only validated structure, not invalid literal locations."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def format_reflection_as_hint(reflection: str) -> str:
    r = (reflection or "").strip()
    if not r:
        return ""
    return "REFLEXION (from last failure):\n" + r


def build_se_recombine_messages_hotpotqa(problem_prompt: str, a: str, b: str, feedback: dict) -> List[Dict[str, str]]:
    """
    SE recombine operator for HotpotQA.
    Combines two candidates; still must output exact 2-line format.
    """
    system = (
        "You are an expert multi-hop QA system.\n"
        "You will be given two candidate answers for the same question and judge feedback.\n"
        "Combine the best parts and fix mistakes.\n"
        "You MUST use ONLY the provided context.\n\n"
        "OUTPUT FORMAT (STRICT — EXACTLY TWO LINES, NOTHING ELSE):\n"
        "Final Answer: <answer>\n"
        "Supporting Facts: TitleA[i], TitleB[j]\n\n"
        "CRITICAL RULES FOR SUPPORTING FACTS:\n"
        "- Each item MUST be exactly: WikipediaTitle[sentence_index]\n"
        "- WikipediaTitle MUST be one of the titles that appear in the provided context headers.\n"
        "- sentence_index MUST be the sentence id from the provided context.\n"
        "- Separate multiple items with commas.\n"
        "- Do NOT output sentence text.\n"
        "- Do NOT output the pattern '[i] sentence ...' (this is INVALID).\n\n"
        "If candidates disagree, choose the one supported by the context and cite the correct facts."
    )

    trace = (feedback.get("trace") or "")[:3000]
    failure_type = feedback.get("failure_type") or "unknown"

    user = (
        "You will be given:\n"
        "1) The question and context\n"
        "2) Candidate answer A\n"
        "3) Candidate answer B\n"
        "4) Judge feedback\n\n"
        "Task:\n"
        "- Use ONLY the given context.\n"
        "- Choose/merge the correct supporting facts and fix missing hops.\n"
        "- Output EXACTLY two lines in the required format.\n\n"
        f"=== QUESTION & CONTEXT ===\n{problem_prompt}\n\n"
        f"=== CANDIDATE A ===\n{a}\n\n"
        f"=== CANDIDATE B ===\n{b}\n\n"
        f"=== JUDGE FEEDBACK ===\n{failure_type}\n{trace}\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def parse_revision_output(text: str, dataset: str = None) -> str:
    ds = (dataset or getattr(config, "DATASET", "humaneval")).strip().lower()

    # For non-code datasets, keep full text but allow optional leading "CAUSE:" line.
    if ds in ("hotpotqa", "musique", "alfworld"):
        t = (text or "").strip()
        if not t:
            return ""
        lines = t.splitlines()
        if lines and lines[0].lstrip().startswith("CAUSE:"):
            return "\n".join(lines[1:]).lstrip("\n")
        return t

    # Default: coding tasks. Allow a single-line CAUSE prefix; return remaining as code.
    t = (text or "").strip()
    if not t:
        return ""
    lines = t.splitlines()
    if lines and lines[0].lstrip().startswith("CAUSE:"):
        return "\n".join(lines[1:]).lstrip("\n")
    return t


# Memory construction prompts and response parsers


def _clip_text(text: str, limit: int) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if limit <= 0 or len(s) <= limit:
        return s
    return s[:limit].rstrip() + " ... <TRUNCATED>"

def _parse_json_obj(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}

def _parse_reasoningbank_items(text: str, max_items: int = 3) -> List[str]:
    s = (text or "").strip()
    if not s:
        return []

    starts = [m.start() for m in re.finditer(r"(?im)^#\s*Memory Item\s+\d+\b", s)]
    items: List[str] = []
    if starts:
        starts.append(len(s))
        for i in range(len(starts) - 1):
            block = s[starts[i]:starts[i + 1]].strip()
            if block:
                items.append(block)
    else:
        # Keep a usable fallback instead of dropping a paid extraction call.
        items = [_clip_text(s, 1400)]

    return items[:max_items]

# A-MEM prompts adapted for EXG's note format. See THIRD_PARTY_NOTICES.md.
def build_amem_metadata_messages(content: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": "Return only a valid JSON object."},
        {
            "role": "user",
            "content": (
                "Generate A-MEM note metadata for the task-solving memory below.\n"
                "Return JSON with keys: keywords (array of strings), context (string), "
                "tags (array of strings). Do not add facts that are not in the memory.\n\n"
                f"Memory:\n{content}"
            ),
        },
    ]


def build_amem_link_messages(note: Dict[str, Any], neighbor_notes: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    neighbor_lines = []
    for i, n in enumerate(neighbor_notes):
        neighbor_lines.append(
            "neighbor_index={idx}\nid={id}\ncontext={context}\nkeywords={keywords}\ntags={tags}\ncontent={content}".format(
                idx=i,
                id=n.get("note_id", ""),
                context=_clip_text(n.get("context", ""), 240),
                keywords=n.get("keywords", []),
                tags=n.get("tags", []),
                content=_clip_text(n.get("content", ""), 700),
            )
        )
    return [
        {"role": "system", "content": "Return only a valid JSON object."},
        {
            "role": "user",
            "content": (
                "You are implementing A-MEM link generation and memory evolution.\n"
                "Given a new task-solving memory note and its nearest memory notes, decide "
                "which notes should be semantically linked. You may also refine the new note "
                "tags/context. Do not create fixed_by, warning, golden, or repair edges.\n\n"
                "Return JSON with keys:\n"
                "- should_evolve: boolean\n"
                "- actions: array, any of strengthen/update_neighbor\n"
                "- suggested_connections: array of neighbor ids or neighbor_index values\n"
                "- context: refined context string for the new note\n"
                "- tags: refined tags array for the new note\n"
                "- new_context_neighborhood: array of context strings, in the same order as Nearest notes\n"
                "- new_tags_neighborhood: array of tag arrays, in the same order as Nearest notes\n"
                "If a neighbor is unchanged, repeat its original context/tags. Do not add facts that are not in the notes.\n\n"
                f"New note id={note.get('note_id')}\n"
                f"context={note.get('context')}\n"
                f"keywords={note.get('keywords')}\n"
                f"tags={note.get('tags')}\n"
                f"content={_clip_text(note.get('content', ''), 900)}\n\n"
                "Nearest notes:\n"
                + "\n\n".join(neighbor_lines)
            ),
        },
    ]


# ReasoningBank prompts adapted for EXG's task format. See THIRD_PARTY_NOTICES.md.
REASONINGBANK_SUCCESSFUL_SI = """
You are an expert in task-solving agents. You will be given a task, the agent output,
and feedback showing that the agent successfully solved the task.

## Guidelines
Extract useful and generalizable insights as memory items. These memory items should
help future agents solve similar tasks.

## Important notes
- First reason why the output succeeded, then summarize the insight.
- Extract at most 3 memory items.
- Do not repeat similar or overlapping items.
- Prefer concrete, actionable procedures over abstract principles.
- Do not copy task-specific literals, answers, product names, or dataset-specific gold labels.

## Output Format
Your output must strictly follow this Markdown format:

```
# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when to use the memory item>
## Content <1-3 sentences describing the transferable insight>
```
"""

REASONINGBANK_FAILED_SI = """
You are an expert in task-solving agents. You will be given a task, the agent output,
and feedback showing that the agent failed to solve the task.

## Guidelines
Extract useful and generalizable lessons as memory items. These memory items should
help future agents avoid similar failures.

## Important notes
- First reflect on why the output failed, then summarize a prevention or recovery strategy.
- Extract at most 3 memory items.
- Do not repeat similar or overlapping items.
- Prefer concrete, actionable recovery procedures over abstract principles.
- Do not copy task-specific literals, answers, product names, or dataset-specific gold labels.

## Output Format
Your output must strictly follow this Markdown format:

```
# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when to use the memory item>
## Content <1-3 sentences describing the transferable lesson>
```
"""

def build_reasoningbank_trajectory(prompt_text: str, code: str, fb: Dict[str, Any], outcome: str) -> str:
    status = "CORRECT" if outcome == "success" else "INCORRECT"
    parts = [
        f"## Task\n{_clip_text(prompt_text, 1800)}",
        f"## Agent Output\n{_clip_text(code, 1600)}",
        f"## Correctness Signal\nThe result is {status}.",
    ]
    failure_type = (fb.get("failure_type") or "").strip()
    if failure_type:
        parts.append(f"## Failure Type\n{failure_type}")
    trace = (fb.get("trace") or "").strip()
    if trace:
        parts.append(f"## Feedback Trace\n{_clip_text(trace, 1000)}")
    return "\n\n".join(parts)


def build_reasoningbank_messages(trajectory: str, outcome: str) -> List[Dict[str, str]]:
    system = REASONINGBANK_SUCCESSFUL_SI if outcome == "success" else REASONINGBANK_FAILED_SI
    return [{"role": "system", "content": system}, {"role": "user", "content": trajectory}]
