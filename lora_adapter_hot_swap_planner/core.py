"""Core rank-memory accounting, bounded-SLA affinity batching, and Belady/LRU eviction."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


MIB = float(1024**2)


class PlannerError(ValueError):
    """Raised on invalid adapter specs, HBM budgets, or inference job queues."""


@dataclass(frozen=True)
class AdapterSpec:
    """LoRA adapter geometry and swap latency characteristics."""

    adapter_id: str
    rank: int
    num_layers: int = 32
    hidden_dim: int = 4096
    target_modules: int = 4
    dtype_bytes: int = 2
    explicit_memory_mb: Optional[float] = None
    swap_base_ms: float = 1.5
    pcie_gbps: float = 16.0

    def __post_init__(self) -> None:
        if not self.adapter_id:
            raise PlannerError("adapter_id must be non-empty.")
        if self.rank <= 0 or self.num_layers <= 0 or self.hidden_dim <= 0 or self.target_modules <= 0:
            raise PlannerError("Adapter rank, layers, hidden_dim, and target_modules must be positive.")
        if self.dtype_bytes <= 0 or self.pcie_gbps <= 0:
            raise PlannerError("dtype_bytes and pcie_gbps must be positive.")
        if self.explicit_memory_mb is not None and self.explicit_memory_mb <= 0:
            raise PlannerError("explicit_memory_mb must be positive.")

    @property
    def memory_mb(self) -> float:
        if self.explicit_memory_mb is not None:
            return float(self.explicit_memory_mb)
        # A (hidden x rank) + B (rank x hidden) per target module per layer
        params = self.num_layers * self.target_modules * (2 * self.rank * self.hidden_dim)
        return (params * self.dtype_bytes) / MIB

    @property
    def load_latency_ms(self) -> float:
        # GB/s -> MB/ms is numerically identical (1 GB/s = 1000 MB/s = 1 MB/ms)
        transfer_ms = self.memory_mb / self.pcie_gbps
        return self.swap_base_ms + transfer_ms


@dataclass(frozen=True)
class InferenceJob:
    """Queued inference request targeting a specific LoRA adapter."""

    job_id: str
    adapter_id: str

    def __post_init__(self) -> None:
        if not self.job_id or not self.adapter_id:
            raise PlannerError("job_id and adapter_id must be non-empty.")


@dataclass(frozen=True)
class PlannerConfig:
    """HBM capacity, slot limits, affinity reordering, and eviction policy."""

    hbm_budget_mb: float = 256.0
    max_active_slots: int = 4
    eviction_policy: str = "belady"  # "belady" or "lru"
    reorder_window: int = 4
    max_wait_steps: int = 3

    def __post_init__(self) -> None:
        if self.hbm_budget_mb <= 0 or self.max_active_slots <= 0:
            raise PlannerError("hbm_budget_mb and max_active_slots must be positive.")
        if self.eviction_policy not in ("belady", "lru"):
            raise PlannerError(f"Unsupported eviction_policy: '{self.eviction_policy}'.")
        if self.reorder_window < 1 or self.max_wait_steps < 0:
            raise PlannerError("Invalid reorder_window or max_wait_steps.")


@dataclass(frozen=True)
class SwapStep:
    step_index: int
    job_id: str
    adapter_id: str
    cache_hit: bool
    evicted_adapters: Tuple[str, ...]
    swap_latency_ms: float
    hbm_used_mb: float
    resident_adapters: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "job_id": self.job_id,
            "adapter_id": self.adapter_id,
            "cache_hit": self.cache_hit,
            "evicted_adapters": list(self.evicted_adapters),
            "swap_latency_ms": round(self.swap_latency_ms, 3),
            "hbm_used_mb": round(self.hbm_used_mb, 3),
            "resident_adapters": list(self.resident_adapters),
        }


@dataclass(frozen=True)
class PlacementPlan:
    total_jobs: int
    cache_hits: int
    cold_swaps: int
    total_swap_latency_ms: float
    peak_hbm_used_mb: float
    fifo_lru_cold_swaps: int
    swaps_saved_vs_fifo_lru: int
    steps: Tuple[SwapStep, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_jobs": self.total_jobs,
            "cache_hits": self.cache_hits,
            "cold_swaps": self.cold_swaps,
            "total_swap_latency_ms": round(self.total_swap_latency_ms, 3),
            "peak_hbm_used_mb": round(self.peak_hbm_used_mb, 3),
            "fifo_lru_cold_swaps": self.fifo_lru_cold_swaps,
            "swaps_saved_vs_fifo_lru": self.swaps_saved_vs_fifo_lru,
            "steps": [s.to_dict() for s in self.steps],
        }


class LoraHotSwapPlanner:
    """Schedules LoRA HBM placement and bounded-SLA affinity batching."""

    def __init__(self, config: Optional[PlannerConfig] = None) -> None:
        self.config = config or PlannerConfig()

    def _simulate(
        self,
        spec_map: Dict[str, AdapterSpec],
        jobs: Sequence[InferenceJob],
        policy: str,
        enable_affinity: bool,
    ) -> Tuple[List[SwapStep], int, float, float]:
        pending: List[Tuple[int, InferenceJob]] = list(enumerate(jobs))
        resident: Dict[str, int] = {}  # adapter_id -> last_used_step
        hbm_used = 0.0
        steps: List[SwapStep] = []
        cold_swaps = 0
        total_latency = 0.0
        peak_hbm = 0.0
        step_idx = 0

        while pending:
            chosen_pos = 0
            if enable_affinity and self.config.reorder_window > 1 and resident:
                head_orig_idx, _ = pending[0]
                head_age = step_idx - head_orig_idx
                # Only reorder if head has not exceeded max_wait_steps
                if head_age < self.config.max_wait_steps:
                    window = min(self.config.reorder_window, len(pending))
                    for pos in range(window):
                        if pending[pos][1].adapter_id in resident:
                            chosen_pos = pos
                            break

            _, job = pending.pop(chosen_pos)
            spec = spec_map[job.adapter_id]
            evicted: List[str] = []
            hit = job.adapter_id in resident
            swap_ms = 0.0

            if not hit:
                cold_swaps += 1
                swap_ms = spec.load_latency_ms
                total_latency += swap_ms

                while (
                    len(resident) >= self.config.max_active_slots
                    or (hbm_used + spec.memory_mb) > self.config.hbm_budget_mb + 1e-9
                ):
                    if not resident:
                        raise PlannerError(f"Adapter '{spec.adapter_id}' ({spec.memory_mb:.2f} MB) exceeds hbm_budget_mb.")
                    if policy == "belady":
                        future_pos: Dict[str, int] = {}
                        for f_idx, (_, f_job) in enumerate(pending):
                            if f_job.adapter_id in resident and f_job.adapter_id not in future_pos:
                                future_pos[f_job.adapter_id] = f_idx
                        victim = max(
                            resident.keys(),
                            key=lambda aid: (future_pos.get(aid, 10**9), -resident[aid]),
                        )
                    else:
                        victim = min(resident.keys(), key=lambda aid: resident[aid])
                    del resident[victim]
                    hbm_used -= spec_map[victim].memory_mb
                    evicted.append(victim)

                resident[job.adapter_id] = step_idx
                hbm_used += spec.memory_mb
            else:
                resident[job.adapter_id] = step_idx

            peak_hbm = max(peak_hbm, hbm_used)
            steps.append(
                SwapStep(
                    step_index=step_idx,
                    job_id=job.job_id,
                    adapter_id=job.adapter_id,
                    cache_hit=hit,
                    evicted_adapters=tuple(evicted),
                    swap_latency_ms=swap_ms,
                    hbm_used_mb=hbm_used,
                    resident_adapters=tuple(sorted(resident.keys())),
                )
            )
            step_idx += 1

        return steps, cold_swaps, total_latency, peak_hbm

    def plan(self, adapters: Sequence[AdapterSpec], jobs: Sequence[InferenceJob]) -> PlacementPlan:
        if not adapters:
            raise PlannerError("At least one AdapterSpec is required.")
        if not jobs:
            raise PlannerError("At least one InferenceJob is required.")
        spec_map: Dict[str, AdapterSpec] = {}
        for a in adapters:
            if a.adapter_id in spec_map:
                raise PlannerError(f"Duplicate adapter_id: '{a.adapter_id}'.")
            if a.memory_mb > self.config.hbm_budget_mb:
                raise PlannerError(f"Adapter '{a.adapter_id}' requires {a.memory_mb:.2f} MB > budget {self.config.hbm_budget_mb:.2f} MB.")
            spec_map[a.adapter_id] = a

        for j in jobs:
            if j.adapter_id not in spec_map:
                raise PlannerError(f"Job '{j.job_id}' references unknown adapter '{j.adapter_id}'.")

        steps, swaps, latency, peak_hbm = self._simulate(
            spec_map,
            jobs,
            policy=self.config.eviction_policy,
            enable_affinity=self.config.reorder_window > 1,
        )
        _, fifo_swaps, _, _ = self._simulate(spec_map, jobs, policy="lru", enable_affinity=False)

        return PlacementPlan(
            total_jobs=len(jobs),
            cache_hits=len(jobs) - swaps,
            cold_swaps=swaps,
            total_swap_latency_ms=latency,
            peak_hbm_used_mb=peak_hbm,
            fifo_lru_cold_swaps=fifo_swaps,
            swaps_saved_vs_fifo_lru=fifo_swaps - swaps,
            steps=tuple(steps),
        )
