# graph_store.py (additions / minimal edits)

import json
import os
from typing import Dict, Any, List
from logger import append_jsonl

RUN_DIR_BUILD = os.getenv("RUN_DIR_BUILD", "runs/build")

CASES_PATH = os.path.join(RUN_DIR_BUILD, "cases.jsonl")
EDGES_FIXED_BY_PATH = os.path.join(RUN_DIR_BUILD, "edges_fixed_by.jsonl")
EDGES_SIMILAR_TO_PATH = os.path.join(RUN_DIR_BUILD, "edges_similar_to.jsonl")

# Task anchor layer
TASK_NODES_PATH = os.path.join(RUN_DIR_BUILD, "task_nodes.jsonl")
EDGES_TASK_CONTAINS_PATH = os.path.join(RUN_DIR_BUILD, "edges_task_contains.jsonl")


def save_case(case: Dict[str, Any]) -> None:
    append_jsonl(CASES_PATH, case)

def save_fixed_by(edge: Dict[str, Any]) -> None:
    append_jsonl(EDGES_FIXED_BY_PATH, edge)

def save_similar_to(edge: Dict[str, Any]) -> None:
    append_jsonl(EDGES_SIMILAR_TO_PATH, edge)

def save_task_node(node: Dict[str, Any]) -> None:
    append_jsonl(TASK_NODES_PATH, node)

def save_task_contains(edge: Dict[str, Any]) -> None:
    append_jsonl(EDGES_TASK_CONTAINS_PATH, edge)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def load_cases() -> List[Dict[str, Any]]:
    return load_jsonl(CASES_PATH)

def load_fixed_by_edges() -> List[Dict[str, Any]]:
    return load_jsonl(EDGES_FIXED_BY_PATH)

def load_similar_to_edges() -> List[Dict[str, Any]]:
    return load_jsonl(EDGES_SIMILAR_TO_PATH)

def load_task_nodes() -> List[Dict[str, Any]]:
    return load_jsonl(TASK_NODES_PATH)

def load_task_contains_edges() -> List[Dict[str, Any]]:
    return load_jsonl(EDGES_TASK_CONTAINS_PATH)
