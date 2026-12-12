from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from src.env.rware_wrapper import ACTION_NOOP, WarehouseSnapshot


@dataclass
class EpisodeResult:
    scenario_id: str
    controller_id: str
    controller_name: str
    seed: int
    steps_run: int
    total_deliveries: int
    avg_delivery_steps: float
    total_stops: int
    wait_noop_steps: int
    blocked_moves: int
    avg_decision_ms: float
    stop_heatmap: np.ndarray


@dataclass
class AggregatedSummary:
    scenario_id: str
    controller_id: str
    controller_name: str
    episodes: int
    mean_deliveries: float
    std_deliveries: float
    mean_delivery_steps: float
    std_delivery_steps: float
    mean_stops: float
    std_stops: float
    mean_wait_noops: float
    mean_blocked_moves: float
    mean_decision_ms: float
    mean_stop_heatmap: np.ndarray = field(repr=False)


class EpisodeMetricsTracker:
    """Registra metricas objetivas de un episodio directamente desde el estado fisico de RWARE."""

    def __init__(
        self,
        scenario_id: str,
        controller_id: str,
        controller_name: str,
        seed: int,
        initial_snapshot: WarehouseSnapshot,
    ) -> None:
        self.scenario_id = scenario_id
        self.controller_id = controller_id
        self.controller_name = controller_name
        self.seed = seed

        self.total_deliveries: int = 0
        self.wait_noop_steps: int = 0
        self.blocked_moves: int = 0
        self.steps_run: int = 0
        self._n_agents: int = initial_snapshot.n_agents

        self._decision_times_ms: List[float] = []
        self._agent_cycle_start: List[int] = [0] * initial_snapshot.n_agents
        self._delivery_durations: List[int] = []
        self.stop_heatmap = np.zeros(
            (initial_snapshot.height, initial_snapshot.width), dtype=np.float32
        )

    def record_step(
        self,
        prev_snapshot: WarehouseSnapshot,
        actions: List[int],
        rewards: List[float],
        info: Dict,
        decision_ms: float,
    ) -> None:
        self.steps_run += 1
        self._decision_times_ms.append(decision_ms)

        blocked_set = set(info.get("blocked_agents", []))

        for ag in prev_snapshot.agents:
            aid = ag.agent_id
            act = int(actions[aid])
            if act == ACTION_NOOP:
                self.wait_noop_steps += 1
                self.stop_heatmap[ag.y, ag.x] += 1.0
            elif aid in blocked_set:
                self.blocked_moves += 1
                self.stop_heatmap[ag.y, ag.x] += 1.0

            if rewards[aid] > 0.0:
                deliveries_count = int(round(rewards[aid]))
                self.total_deliveries += deliveries_count
                duration = max(1, self.steps_run - self._agent_cycle_start[aid])
                self._delivery_durations.append(duration)
                self._agent_cycle_start[aid] = self.steps_run

    def finalize(self) -> EpisodeResult:
        total_agent_steps = float(max(1, self.steps_run * self._n_agents))
        if self.total_deliveries > 0:
            # Pasos-robot efectivos por entrega completada (incluye tiempo perdido en bloqueos)
            avg_deliv = total_agent_steps / float(self.total_deliveries)
        else:
            avg_deliv = total_agent_steps

        avg_ms = (
            float(np.mean(self._decision_times_ms))
            if self._decision_times_ms
            else 0.0
        )
        total_stops = self.wait_noop_steps + self.blocked_moves

        return EpisodeResult(
            scenario_id=self.scenario_id,
            controller_id=self.controller_id,
            controller_name=self.controller_name,
            seed=self.seed,
            steps_run=self.steps_run,
            total_deliveries=self.total_deliveries,
            avg_delivery_steps=avg_deliv,
            total_stops=total_stops,
            wait_noop_steps=self.wait_noop_steps,
            blocked_moves=self.blocked_moves,
            avg_decision_ms=avg_ms,
            stop_heatmap=self.stop_heatmap.copy(),
        )


def aggregate_results(results: List[EpisodeResult]) -> List[AggregatedSummary]:
    grouped: Dict[tuple, List[EpisodeResult]] = {}
    order_keys: List[tuple] = []
    for r in results:
        key = (r.scenario_id, r.controller_id)
        if key not in grouped:
            grouped[key] = []
            order_keys.append(key)
        grouped[key].append(r)

    summaries: List[AggregatedSummary] = []
    for key in order_keys:
        items = grouped[key]
        first = items[0]
        delivs = [float(x.total_deliveries) for x in items]
        dsteps = [float(x.avg_delivery_steps) for x in items]
        stops = [float(x.total_stops) for x in items]
        noops = [float(x.wait_noop_steps) for x in items]
        blocked = [float(x.blocked_moves) for x in items]
        dms = [float(x.avg_decision_ms) for x in items]
        heatmaps = np.stack([x.stop_heatmap for x in items], axis=0)

        summaries.append(
            AggregatedSummary(
                scenario_id=first.scenario_id,
                controller_id=first.controller_id,
                controller_name=first.controller_name,
                episodes=len(items),
                mean_deliveries=float(np.mean(delivs)),
                std_deliveries=float(np.std(delivs)),
                mean_delivery_steps=float(np.mean(dsteps)),
                std_delivery_steps=float(np.std(dsteps)),
                mean_stops=float(np.mean(stops)),
                std_stops=float(np.std(stops)),
                mean_wait_noops=float(np.mean(noops)),
                mean_blocked_moves=float(np.mean(blocked)),
                mean_decision_ms=float(np.mean(dms)),
                mean_stop_heatmap=np.mean(heatmaps, axis=0),
            )
        )
    return summaries
