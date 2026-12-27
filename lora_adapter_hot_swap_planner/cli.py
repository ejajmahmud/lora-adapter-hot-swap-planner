"""CLI entrypoint for lora-adapter-hot-swap-planner."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import AdapterSpec, InferenceJob, LoraHotSwapPlanner, PlannerConfig, PlannerError


def _run_demo() -> Dict[str, Any]:
    adapters = [
        AdapterSpec("sql-r16", rank=16, explicit_memory_mb=48.0),
        AdapterSpec("code-r32", rank=32, explicit_memory_mb=96.0),
        AdapterSpec("legal-r16", rank=16, explicit_memory_mb=48.0),
    ]
    jobs = [
        InferenceJob("j1", "sql-r16"),
        InferenceJob("j2", "code-r32"),
        InferenceJob("j3", "legal-r16"),
        InferenceJob("j4", "sql-r16"),
        InferenceJob("j5", "code-r32"),
        InferenceJob("j6", "sql-r16"),
    ]
    cfg = PlannerConfig(hbm_budget_mb=144.0, max_active_slots=2, eviction_policy="belady", reorder_window=4)
    plan = LoraHotSwapPlanner(cfg).plan(adapters, jobs)
    return {"demo": True, "plan": plan.to_dict()}


def _run_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    cfg = PlannerConfig(**payload.get("config", {}))
    adapters = [AdapterSpec(**a) for a in payload["adapters"]]
    jobs = [InferenceJob(**j) for j in payload["jobs"]]
    return LoraHotSwapPlanner(cfg).plan(adapters, jobs).to_dict()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lora-adapter-hot-swap-planner",
        description="Schedule multi-tenant LoRA adapters across GPU HBM slots with Belady/LRU eviction.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in HBM hot-swap scheduling demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with config, adapters, and jobs")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _run_demo()
    elif args.input:
        try:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            out = _run_payload(payload)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, PlannerError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
    else:
        parser.error("Provide --demo or --input <path>")
        return 2

    if args.json or args.demo or args.input:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
