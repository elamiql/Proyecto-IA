import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.env.rware_wrapper import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_RIGHT,
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    AgentState,
    WarehouseSnapshot,
)

DIRECTION_DELTAS: Dict[int, Tuple[int, int]] = {
    DIR_UP: (0, -1),
    DIR_DOWN: (0, 1),
    DIR_LEFT: (-1, 0),
    DIR_RIGHT: (1, 0),
}

# Orden circular horario exacto usado internamente por rware.warehouse.Agent.req_direction
_CLOCKWISE_DIRS: List[int] = [DIR_UP, DIR_RIGHT, DIR_DOWN, DIR_LEFT]
_RIGHT_TURN_MAP: Dict[int, int] = {
    DIR_UP: DIR_RIGHT,
    DIR_RIGHT: DIR_DOWN,
    DIR_DOWN: DIR_LEFT,
    DIR_LEFT: DIR_UP,
}
_LEFT_TURN_MAP: Dict[int, int] = {
    DIR_UP: DIR_LEFT,
    DIR_LEFT: DIR_DOWN,
    DIR_DOWN: DIR_RIGHT,
    DIR_RIGHT: DIR_UP,
}
_OPPOSITE_DIR_MAP: Dict[int, int] = {
    DIR_UP: DIR_DOWN,
    DIR_DOWN: DIR_UP,
    DIR_LEFT: DIR_RIGHT,
    DIR_RIGHT: DIR_LEFT,
}


def turn_right(direction: int) -> int:
    return _RIGHT_TURN_MAP[direction]


def turn_left(direction: int) -> int:
    return _LEFT_TURN_MAP[direction]


def forward_pos(
    x: int, y: int, direction: int, width: int, height: int
) -> Tuple[int, int]:
    dx, dy = DIRECTION_DELTAS[direction]
    nx = min(max(0, x + dx), width - 1)
    ny = min(max(0, y + dy), height - 1)
    return nx, ny


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def min_turns_to_target(
    direction: int, pos: Tuple[int, int], target: Tuple[int, int]
) -> int:
    """Cota inferior admisible de giros de 90 grados requeridos para llegar a target."""
    dx = target[0] - pos[0]
    dy = target[1] - pos[1]
    if dx == 0 and dy == 0:
        return 0

    req_dirs = []
    if dx > 0:
        req_dirs.append(DIR_RIGHT)
    elif dx < 0:
        req_dirs.append(DIR_LEFT)

    if dy > 0:
        req_dirs.append(DIR_DOWN)
    elif dy < 0:
        req_dirs.append(DIR_UP)

    if len(req_dirs) == 1:
        req = req_dirs[0]
        if direction == req:
            return 0
        if _OPPOSITE_DIR_MAP[direction] == req:
            return 2
        return 1

    # dx != 0 y dy != 0: se necesitaran ambos ejes perpendiculares en algun momento
    if direction in req_dirs:
        return 1
    return 2


def is_cell_walkable(
    x: int,
    y: int,
    carrying_shelf: bool,
    snapshot: WarehouseSnapshot,
    agent_current_pos: Optional[Tuple[int, int]] = None,
) -> bool:
    if x < 0 or x >= snapshot.width or y < 0 or y >= snapshot.height:
        return False
    if agent_current_pos is not None and (x, y) == agent_current_pos:
        return True
    if carrying_shelf and snapshot.shelves_grid[y, x] > 0:
        return False
    return True


def astar_single_agent(
    agent: AgentState,
    target_pos: Tuple[int, int],
    snapshot: WarehouseSnapshot,
    cell_penalty_map: Optional[np.ndarray] = None,
    treat_other_agents_as_obstacles: bool = False,
    max_expansions: int = 3000,
) -> List[int]:
    """Busqueda A* para un agente en (x, y, direction) sin dimension temporal."""
    start_pos = (agent.x, agent.y)
    if start_pos == target_pos:
        return []

    carrying = agent.carrying_shelf_id is not None
    if not is_cell_walkable(target_pos[0], target_pos[1], carrying, snapshot, start_pos):
        return []

    start_state = (agent.x, agent.y, agent.direction)
    h0 = manhattan_distance(start_pos, target_pos) + min_turns_to_target(
        agent.direction, start_pos, target_pos
    )

    open_heap: List[Tuple[float, float, int, Tuple[int, int, int]]] = []
    counter = 0
    heapq.heappush(open_heap, (float(h0), 0.0, counter, start_state))

    g_best: Dict[Tuple[int, int, int], float] = {start_state: 0.0}
    came_from: Dict[Tuple[int, int, int], Tuple[Tuple[int, int, int], int]] = {}
    expansions = 0

    while open_heap and expansions < max_expansions:
        _, g_cur, _, state = heapq.heappop(open_heap)
        if g_cur > g_best.get(state, float("inf")) + 1e-9:
            continue

        x, y, d = state
        if (x, y) == target_pos:
            actions: List[int] = []
            cur = state
            while cur in came_from:
                prev_state, act = came_from[cur]
                actions.append(act)
                cur = prev_state
            actions.reverse()
            return actions

        expansions += 1

        # Transiciones: avanzar, girar izquierda, girar derecha
        candidates: List[Tuple[int, Tuple[int, int, int], float]] = []

        nx, ny = forward_pos(x, y, d, snapshot.width, snapshot.height)
        if (nx, ny) != (x, y) and is_cell_walkable(nx, ny, carrying, snapshot, start_pos):
            blocked_by_agent = (
                treat_other_agents_as_obstacles
                and snapshot.agents_grid[ny, nx] > 0
                and snapshot.agents_grid[ny, nx] != (agent.agent_id + 1)
            )
            if not blocked_by_agent:
                extra = float(cell_penalty_map[ny, nx]) if cell_penalty_map is not None else 0.0
                candidates.append((ACTION_FORWARD, (nx, ny, d), 1.0 + max(0.0, extra)))

        candidates.append((ACTION_LEFT, (x, y, turn_left(d)), 1.0))
        candidates.append((ACTION_RIGHT, (x, y, turn_right(d)), 1.0))

        for act, nxt, step_cost in candidates:
            ng = g_cur + step_cost
            if ng + 1e-9 < g_best.get(nxt, float("inf")):
                g_best[nxt] = ng
                came_from[nxt] = (state, act)
                npos = (nxt[0], nxt[1])
                h = manhattan_distance(npos, target_pos) + min_turns_to_target(
                    nxt[2], npos, target_pos
                )
                counter += 1
                heapq.heappush(open_heap, (ng + h, ng, counter, nxt))

    return []
