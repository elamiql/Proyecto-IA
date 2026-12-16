from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.env.scenarios import ScenarioConfig, get_scenario_config, make_rware_env

# Acciones discretas de RWARE (coinciden con rware.warehouse.Action)
ACTION_NOOP = 0
ACTION_FORWARD = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_TOGGLE_LOAD = 4

ACTION_NAMES: Dict[int, str] = {
    ACTION_NOOP: "NOOP",
    ACTION_FORWARD: "FORWARD",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
    ACTION_TOGGLE_LOAD: "TOGGLE_LOAD",
}

# Direcciones de RWARE (coinciden con rware.warehouse.Direction)
DIR_UP = 0
DIR_DOWN = 1
DIR_LEFT = 2
DIR_RIGHT = 3

DIRECTION_NAMES: Dict[int, str] = {
    DIR_UP: "UP",
    DIR_DOWN: "DOWN",
    DIR_LEFT: "LEFT",
    DIR_RIGHT: "RIGHT",
}


@dataclass(frozen=True)
class AgentState:
    agent_id: int
    x: int
    y: int
    direction: int
    carrying_shelf_id: Optional[int]
    carrying_requested_shelf: bool
    on_highway: bool
    wait_steps: int
    was_blocked: bool


@dataclass(frozen=True)
class ShelfState:
    shelf_id: int
    x: int
    y: int
    is_requested: bool
    is_carried: bool


@dataclass
class WarehouseSnapshot:
    step_idx: int
    width: int
    height: int
    n_agents: int
    agents: List[AgentState]
    shelves: List[ShelfState]
    requested_shelves: List[ShelfState]
    goals: List[Tuple[int, int]]
    highways: np.ndarray
    agents_grid: np.ndarray
    shelves_grid: np.ndarray
    empty_storage_cells: List[Tuple[int, int]]


class RwareAdapter:
    """Adaptador unificado sobre Gymnasium/RWARE que expone WarehouseSnapshot en cada paso."""

    def __init__(
        self,
        scenario_id: str = "normal_baja",
        max_steps: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        self.scenario_config: ScenarioConfig = get_scenario_config(scenario_id)
        self.scenario_id: str = scenario_id
        self.max_steps: int = (
            max_steps if max_steps is not None else self.scenario_config.default_max_steps
        )
        self.render_mode: Optional[str] = render_mode
        self.env = make_rware_env(
            scenario_id=scenario_id,
            max_steps=self.max_steps,
            render_mode=render_mode,
        )
        self.raw_env = self.env.unwrapped

        self._step_idx: int = 0
        self._wait_steps: List[int] = []
        self._was_blocked: List[bool] = []
        self._last_raw_obs = None

    def reset(self, seed: Optional[int] = None) -> WarehouseSnapshot:
        self._last_raw_obs, _ = self.env.reset(seed=seed)
        self.raw_env = self.env.unwrapped
        n_agents = self.raw_env.n_agents
        self._step_idx = 0
        self._wait_steps = [0] * n_agents
        self._was_blocked = [False] * n_agents
        return self._build_snapshot()

    def step(
        self, actions: List[int]
    ) -> Tuple[WarehouseSnapshot, List[float], bool, bool, Dict]:
        n_agents = self.raw_env.n_agents
        if len(actions) != n_agents:
            raise ValueError(f"Se esperaban {n_agents} acciones, se recibieron {len(actions)}")

        clean_actions = [int(a) for a in actions]
        prev_positions = [(ag.x, ag.y) for ag in self.raw_env.agents]

        self._last_raw_obs, rewards, terminated, truncated, raw_info = self.env.step(
            clean_actions
        )
        self._step_idx += 1

        blocked_agents: List[int] = []
        for idx, ag in enumerate(self.raw_env.agents):
            cur_pos = (ag.x, ag.y)
            moved = cur_pos != prev_positions[idx]
            blocked = (clean_actions[idx] == ACTION_FORWARD) and (not moved)
            self._was_blocked[idx] = blocked
            if blocked:
                blocked_agents.append(idx)

            if moved:
                self._wait_steps[idx] = 0
            else:
                self._wait_steps[idx] += 1

        rewards_list = [float(r) for r in rewards]
        deliveries_this_step = int(round(sum(r for r in rewards_list if r > 0.0)))

        info = dict(raw_info) if raw_info else {}
        info["deliveries_this_step"] = deliveries_this_step
        info["blocked_agents"] = blocked_agents
        info["raw_obs"] = self._last_raw_obs

        snapshot = self._build_snapshot()
        return snapshot, rewards_list, bool(terminated), bool(truncated), info

    def render(self) -> None:
        self.raw_env.render()

    def close(self) -> None:
        self.env.close()

    def _build_snapshot(self) -> WarehouseSnapshot:
        raw = self.raw_env
        height, width = int(raw.grid_size[0]), int(raw.grid_size[1])
        highways = raw.highways.copy().astype(np.uint8)
        requested_ids = {s.id for s in raw.request_queue}
        carried_ids = {
            ag.carrying_shelf.id
            for ag in raw.agents
            if ag.carrying_shelf is not None
        }

        agents_grid = np.zeros((height, width), dtype=np.int32)
        shelves_grid = np.zeros((height, width), dtype=np.int32)

        shelves_list: List[ShelfState] = []
        requested_list: List[ShelfState] = []
        for s in raw.shelfs:
            is_req = s.id in requested_ids
            is_car = s.id in carried_ids
            st = ShelfState(
                shelf_id=int(s.id),
                x=int(s.x),
                y=int(s.y),
                is_requested=is_req,
                is_carried=is_car,
            )
            shelves_list.append(st)
            if is_req:
                requested_list.append(st)
            # shelves_grid registra unicamente estanterias estacionadas (no cargadas)
            if not is_car:
                shelves_grid[st.y, st.x] = st.shelf_id

        agents_list: List[AgentState] = []
        for idx, ag in enumerate(raw.agents):
            ax, ay = int(ag.x), int(ag.y)
            agents_grid[ay, ax] = idx + 1
            carried_id = int(ag.carrying_shelf.id) if ag.carrying_shelf is not None else None
            carrying_req = (carried_id is not None) and (carried_id in requested_ids)
            agents_list.append(
                AgentState(
                    agent_id=idx,
                    x=ax,
                    y=ay,
                    direction=int(ag.dir.value),
                    carrying_shelf_id=carried_id,
                    carrying_requested_shelf=carrying_req,
                    on_highway=bool(highways[ay, ax] == 1),
                    wait_steps=self._wait_steps[idx],
                    was_blocked=self._was_blocked[idx],
                )
            )

        empty_storage_cells: List[Tuple[int, int]] = []
        for y in range(height):
            for x in range(width):
                if highways[y, x] == 0 and shelves_grid[y, x] == 0:
                    empty_storage_cells.append((x, y))

        goals = [(int(gx), int(gy)) for gx, gy in raw.goals]

        return WarehouseSnapshot(
            step_idx=self._step_idx,
            width=width,
            height=height,
            n_agents=int(raw.n_agents),
            agents=agents_list,
            shelves=shelves_list,
            requested_shelves=requested_list,
            goals=goals,
            highways=highways,
            agents_grid=agents_grid,
            shelves_grid=shelves_grid,
            empty_storage_cells=empty_storage_cells,
        )
