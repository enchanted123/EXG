# logger.py
import json
import os
import time
import hashlib
import re
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    """
    Append one JSON record per line (JSONL). Creates parent directory if needed.
    """
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    line = json.dumps(record, ensure_ascii=False) + "\n"
    for attempt in range(8):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
            return
        except PermissionError:
            if attempt == 7 or os.path.isdir(path):
                raise
            time.sleep(0.25 * (attempt + 1))

def now_ts() -> int:
    """
    Unix timestamp in seconds.
    """
    return int(time.time())


def _is_sensitive_config_name(name: str) -> bool:
    """Redact actual credential fields without hiding ordinary token limits."""
    return bool(re.search(r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD)$", str(name).upper()))

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _dataset_artifact_provenance(dataset: str, config) -> Dict[str, Any]:
    path_key = {
        "alfworld": "ALFWORLD_PATH",
        "hotpotqa": "HOTPOTQA_PATH",
        "musique": "MUSIQUE_PATH",
        "evalplus": "EVALPLUS_PATH",
    }.get(dataset, "")
    raw_path = str(getattr(config, path_key, "") or "").strip() if path_key else ""
    result: Dict[str, Any] = {
        "config_field": path_key or None,
        "path": raw_path or None,
        "exists": False,
        "size_bytes": None,
        "sha256": None,
    }
    if not raw_path:
        result["note"] = "no local dataset artifact configured"
        if dataset == "evalplus":
            try:
                from importlib.metadata import version
                from evalplus.data import get_human_eval_plus_hash

                result.update(
                    {
                        "source": "evalplus_package",
                        "package_version": version("evalplus"),
                        "dataset_hash": get_human_eval_plus_hash(),
                        "judge": "base_and_plus_tests",
                    }
                )
            except Exception as exc:
                result["package_provenance_error"] = f"{type(exc).__name__}: {exc}"
        return result

    path = Path(raw_path).expanduser()
    try:
        path = path.resolve()
        result["path"] = str(path)
        result["exists"] = path.is_file()
        if not path.is_file():
            result["error"] = "configured dataset path is not a file"
            return result
        result["size_bytes"] = path.stat().st_size
        result["sha256"] = _sha256_file(path)

        sidecar = path.with_suffix(path.suffix + ".manifest.json")
        if sidecar.is_file():
            result["sidecar_manifest"] = {
                "path": str(sidecar.resolve()),
                "size_bytes": sidecar.stat().st_size,
                "sha256": _sha256_file(sidecar),
            }
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result

def _ollama_model_provenance(config) -> Dict[str, Any]:
    provider = str(getattr(config, "LLM_PROVIDER", "") or "").strip().lower()
    requested_model = str(getattr(config, "MODEL_NAME", "") or "").strip()
    result: Dict[str, Any] = {
        "provider": provider or None,
        "requested_model": requested_model or None,
        "resolved_name": None,
        "digest": None,
        "size_bytes": None,
        "modified_at": None,
        "details": None,
    }
    if provider != "ollama":
        result["note"] = "model digest lookup is implemented for Ollama runs"
        return result

    base_url = str(getattr(config, "OLLAMA_BASE_URL", "http://localhost:11434") or "").rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    result["server_base_url"] = base_url
    try:
        req = urllib.request.Request(base_url + "/api/tags", method="GET")
        timeout = min(15.0, max(1.0, float(getattr(config, "LLM_TIMEOUT_SECONDS", 300.0))))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", []) if isinstance(payload, dict) else []
        match = next(
            (
                item
                for item in models
                if isinstance(item, dict)
                and requested_model in {str(item.get("name") or ""), str(item.get("model") or "")}
            ),
            None,
        )
        if match is None:
            result["error"] = "requested model was not returned by Ollama /api/tags"
            result["available_models"] = [
                str(item.get("name") or item.get("model") or "")
                for item in models[:20]
                if isinstance(item, dict)
            ]
            return result
        result.update(
            {
                "resolved_name": str(match.get("name") or match.get("model") or "") or None,
                "digest": str(match.get("digest") or "") or None,
                "size_bytes": match.get("size"),
                "modified_at": match.get("modified_at"),
                "details": match.get("details") if isinstance(match.get("details"), dict) else None,
            }
        )
    except (OSError, ValueError, json.JSONDecodeError, urllib.error.URLError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result

def build_run_provenance(*, dataset: str, run_id: str, groups, config, code_dir: Path) -> Dict[str, Any]:
    """Return a secret-free, reproducible snapshot of code and configuration."""
    config_snapshot: Dict[str, Any] = {}
    for name in sorted(x for x in dir(config) if x.isupper()):
        value = getattr(config, name)
        if _is_sensitive_config_name(name):
            config_snapshot[name] = "<redacted>" if value else "<unset>"
        elif isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
            config_snapshot[name] = value

    code_dir = Path(code_dir).resolve()
    digest = hashlib.sha256()
    for path in sorted(code_dir.rglob("*.py")):
        relative = path.relative_to(code_dir)
        if any(part in {"tests", "__pycache__"} for part in relative.parts):
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(path.read_bytes())

    git_commit = None
    git_dirty = None
    repo_dir = code_dir.parent
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty_output = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        git_dirty = bool(dirty_output.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "dataset": dataset,
        "groups": list(groups),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_source_sha256": digest.hexdigest(),
        "dataset_artifact": _dataset_artifact_provenance(dataset, config),
        "model_artifact": _ollama_model_provenance(config),
        "config": config_snapshot,
    }


def _empty_usage() -> Dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

def _add_usage(dst: Dict[str, int], src: Dict[str, Any]) -> None:
    for k in ("input_tokens", "output_tokens", "total_tokens"):
        dst[k] = int(dst.get(k, 0) or 0) + int(src.get(k, 0) or 0)
