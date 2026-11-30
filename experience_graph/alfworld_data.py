#!/usr/bin/env python3
"""Build a deterministic, public-instance-deduplicated ALFWorld JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


TASK_TYPES = (
    "pick_and_place",
    "clean_and_place",
    "heat_and_place",
    "cool_and_place",
    "examine",
    "pick_two",
)
ACT_RE = re.compile(r"(?:^|\n)\s*Act:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _first_user(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for message in messages:
        if isinstance(message, dict) and str(message.get("role", "")).lower() == "user":
            return str(message.get("content") or "").strip()
    return ""


def _actions(messages: Any) -> List[str]:
    if not isinstance(messages, list):
        return []
    result = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = str(message.get("content") or "")
        result.extend(m.group(1).strip() for m in ACT_RE.finditer(content) if m.group(1).strip())
    return result


def _stable_rank(seed: int, task_type: str, key: str) -> str:
    return hashlib.sha256(f"{seed}\0{task_type}\0{key}".encode("utf-8")).hexdigest()


def build(
    sources: Iterable[str],
    output: Path,
    per_type: int = 500,
    seed: int = 6,
    success_only: bool = True,
    deduplicate_public_instances: bool = True,
) -> Dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("install the 'datasets' package to build the balanced file") from exc

    source_names = list(sources)
    candidates: Dict[str, Dict[str, Tuple[str, Dict[str, Any]]]] = defaultdict(dict)
    raw_counts: Counter[str] = Counter()
    included_counts: Counter[str] = Counter()
    outcome_counts: Dict[str, Counter[str]] = defaultdict(Counter)

    for source in source_names:
        dataset = load_dataset(source, split="train")
        source_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", source).strip("_")
        for idx, example in enumerate(dataset):
            row = dict(example)
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            task_type = str(row.get("task_type") or metadata.get("task_type") or "").strip().lower()
            if task_type not in TASK_TYPES:
                continue
            raw_counts[task_type] += 1
            outcome = str(metadata.get("trajectory_outcome", "success") or "success").strip().lower()
            outcome_counts[task_type][outcome] += 1
            if success_only and outcome != "success":
                continue
            instruction = str(
                row.get("instruction")
                or row.get("task")
                or metadata.get("description")
                or ""
            ).strip()
            initial_observation = str(
                row.get("initial_observation") or _first_user(row.get("messages"))
            ).strip()
            actions = list(row.get("action_seq") or row.get("actions") or _actions(row.get("messages")))
            actions = [str(action).strip() for action in actions if str(action).strip()]
            if not instruction or not initial_observation or not actions:
                continue
            included_counts[task_type] += 1
            if deduplicate_public_instances:
                public_key = "\n".join(
                    [
                        re.sub(r"\s+", " ", instruction).strip().lower(),
                        re.sub(r"\s+", " ", initial_observation).strip().lower(),
                    ]
                )
            else:
                public_key = f"{source}\0{idx}"
            normalized = {
                "task_id": f"{source_slug}/{idx}",
                "instruction": instruction,
                "initial_observation": initial_observation,
                "action_seq": actions,
                "task_type": task_type,
                "difficulty": str(row.get("difficulty") or metadata.get("difficulty") or ""),
                "num_steps": int(row.get("num_steps") or metadata.get("num_steps") or len(actions)),
                "metadata": {
                    **metadata,
                    "source_dataset": source,
                    "source_index": idx,
                    "balanced_seed": seed,
                },
            }
            rank = _stable_rank(seed, task_type, public_key)
            existing = candidates[task_type].get(public_key)
            if existing is None or rank < existing[0]:
                candidates[task_type][public_key] = (rank, normalized)

    unique_counts = {task_type: len(candidates[task_type]) for task_type in TASK_TYPES}
    insufficient = {k: v for k, v in unique_counts.items() if v < per_type}
    if insufficient:
        raise ValueError(
            f"not enough unique public instances for per_type={per_type}: {insufficient}"
        )

    selected: List[Dict[str, Any]] = []
    for task_type in TASK_TYPES:
        ranked = sorted(candidates[task_type].values(), key=lambda pair: pair[0])
        selected.extend(row for _, row in ranked[:per_type])

    output.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
    encoded = content.encode("utf-8")
    # Byte-level writing keeps the artifact hash identical on Windows/Linux.
    output.write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": source_names,
        "selection": (
            "sha256(seed, task_type, normalized instruction + initial observation)"
            if deduplicate_public_instances
            else "sha256(seed, task_type, source dataset + source row index)"
        ),
        "success_only": success_only,
        "deduplicate_public_instances": deduplicate_public_instances,
        "seed": seed,
        "per_type": per_type,
        "task_types": list(TASK_TYPES),
        "raw_counts": dict(raw_counts),
        "included_valid_counts": dict(included_counts),
        "source_outcome_counts": {k: dict(v) for k, v in outcome_counts.items()},
        "unique_public_instance_counts": unique_counts,
        "selected_counts": dict(Counter(row["task_type"] for row in selected)),
        "output": str(output.resolve()),
        "output_sha256": digest,
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        help="Hugging Face dataset id; repeat for multiple sources",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-type", type=int, default=500)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument(
        "--all-outcomes",
        action="store_true",
        help="include every source row, including deliberately failed trajectories",
    )
    parser.add_argument(
        "--keep-duplicate-public-instances",
        action="store_true",
        help="preserve source rows exactly instead of deduplicating public prompts",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    sources = args.sources or [
        "u-10bei/sft_alfworld_trajectory_dataset_v4",
        "u-10bei/sft_alfworld_trajectory_dataset_v5",
    ]
    manifest = build(
        sources,
        args.output,
        per_type=args.per_type,
        seed=args.seed,
        success_only=not args.all_outcomes,
        deduplicate_public_instances=not args.keep_duplicate_public_instances,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
