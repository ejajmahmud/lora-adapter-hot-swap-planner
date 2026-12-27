"""Unit tests for lora-adapter-hot-swap-planner."""
import io
import json
import unittest
from contextlib import redirect_stdout

from lora_adapter_hot_swap_planner import (
    AdapterSpec,
    InferenceJob,
    LoraHotSwapPlanner,
    PlannerConfig,
    PlannerError,
)
from lora_adapter_hot_swap_planner.cli import main as cli_main


class TestLoraAdapterHotSwapPlanner(unittest.TestCase):
    def test_rank_memory_scales_linearly_with_rank(self) -> None:
        r16 = AdapterSpec("a16", rank=16, num_layers=32, hidden_dim=4096, target_modules=4, dtype_bytes=2)
        r32 = AdapterSpec("a32", rank=32, num_layers=32, hidden_dim=4096, target_modules=4, dtype_bytes=2)
        self.assertAlmostEqual(r32.memory_mb, r16.memory_mb * 2.0, places=5)

    def test_belady_and_affinity_reduces_swaps_over_fifo_lru(self) -> None:
        adapters = [
            AdapterSpec("a", rank=16, explicit_memory_mb=50.0),
            AdapterSpec("b", rank=16, explicit_memory_mb=50.0),
            AdapterSpec("c", rank=16, explicit_memory_mb=50.0),
        ]
        jobs = [
            InferenceJob("1", "a"),
            InferenceJob("2", "b"),
            InferenceJob("3", "c"),
            InferenceJob("4", "a"),
            InferenceJob("5", "b"),
            InferenceJob("6", "a"),
        ]
        cfg = PlannerConfig(hbm_budget_mb=100.0, max_active_slots=2, eviction_policy="belady", reorder_window=4)
        plan = LoraHotSwapPlanner(cfg).plan(adapters, jobs)
        self.assertLess(plan.cold_swaps, plan.fifo_lru_cold_swaps)
        self.assertGreater(plan.swaps_saved_vs_fifo_lru, 0)

    def test_hbm_budget_never_exceeded(self) -> None:
        adapters = [
            AdapterSpec("small", rank=8, explicit_memory_mb=30.0),
            AdapterSpec("med", rank=16, explicit_memory_mb=60.0),
            AdapterSpec("large", rank=32, explicit_memory_mb=80.0),
        ]
        jobs = [InferenceJob("1", "small"), InferenceJob("2", "med"), InferenceJob("3", "large")]
        plan = LoraHotSwapPlanner(PlannerConfig(hbm_budget_mb=100.0, max_active_slots=4)).plan(adapters, jobs)
        self.assertLessEqual(plan.peak_hbm_used_mb, 100.0)

    def test_max_wait_steps_prevents_head_starvation(self) -> None:
        adapters = [
            AdapterSpec("a", rank=8, explicit_memory_mb=50.0),
            AdapterSpec("b", rank=8, explicit_memory_mb=50.0),
        ]
        jobs = [
            InferenceJob("j1", "a"),
            InferenceJob("j_cold", "b"),
            InferenceJob("j2", "a"),
            InferenceJob("j3", "a"),
        ]
        cfg = PlannerConfig(hbm_budget_mb=50.0, max_active_slots=1, reorder_window=4, max_wait_steps=1)
        plan = LoraHotSwapPlanner(cfg).plan(adapters, jobs)
        # j_cold must run by step index 2 at latest
        cold_step = next(s.step_index for s in plan.steps if s.job_id == "j_cold")
        self.assertLessEqual(cold_step, 2)

    def test_error_handling_for_oversized_and_unknown_adapters(self) -> None:
        with self.assertRaises(PlannerError):
            PlannerConfig(eviction_policy="random")
        with self.assertRaises(PlannerError):
            LoraHotSwapPlanner(PlannerConfig(hbm_budget_mb=20.0)).plan(
                [AdapterSpec("big", rank=16, explicit_memory_mb=50.0)],
                [InferenceJob("j1", "big")],
            )
        with self.assertRaises(PlannerError):
            LoraHotSwapPlanner().plan(
                [AdapterSpec("a", rank=16, explicit_memory_mb=10.0)],
                [InferenceJob("j1", "missing")],
            )

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertGreater(data["plan"]["cache_hits"], 0)


if __name__ == "__main__":
    unittest.main()
