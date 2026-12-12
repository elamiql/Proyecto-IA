from collections import deque
import heapq
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from src.agents.base_controller import BaseWarehouseController
from src.env.rware_wrapper import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_TOGGLE_LOAD,
    AgentState,
    WarehouseSnapshot,
)
from src.utils.pathfinding import (
    forward_pos,
    is_cell_walkable,
    manhattan_distance,
    min_turns_to_target,
    turn_left,
    turn_right,
)
from src.utils.task_allocator import AgentTask, TaskAllocator


class ReservationTable:
    """Tabla de reservas espacio-temporales para prevenir colisiones de celda y cruces."""

    def __init__(self) -> None:
        self._vertex_reservations: Dict[Tuple[int, int, int], int] = {}
        self._edge_reservations: Dict[
            Tuple[Tuple[int, int], Tuple[int, int], int], int
        ] = {}
        self._reserved_cells_by_time: Dict[int, Set[Tuple[int, int]]] = {}

    def clear(self) -> None:
        self._vertex_reservations.clear()
        self._edge_reservations.clear()
        self._reserved_cells_by_time.clear()

    def reserve_vertex(self, x: int, y: int, t: int, agent_id: int) -> None:
        self._vertex_reservations[(x, y, t)] = agent_id
        if t not in self._reserved_cells_by_time:
            self._reserved_cells_by_time[t] = set()
        self._reserved_cells_by_time[t].add((x, y))

    def reserve_edge(
        self,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        t_next: int,
        agent_id: int,
    ) -> None:
        self._edge_reservations[(from_pos, to_pos, t_next)] = agent_id

    def reserve_stationary(
        self, x: int, y: int, t_start: int, t_end: int, agent_id: int
    ) -> None:
        for t in range(t_start, t_end + 1):
            self.reserve_vertex(x, y, t, agent_id)
            if t > t_start:
                self.reserve_edge((x, y), (x, y), t, agent_id)

    def has_conflict(
        self,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        t_next: int,
        agent_id: int,
    ) -> bool:
        occ = self._vertex_reservations.get((to_pos[0], to_pos[1], t_next))
        if occ is not None and occ != agent_id:
            return True

        # Conflicto de intercambio frontal (swap): otro agente viaja de to_pos a from_pos en t_next
        if from_pos != to_pos:
            swap_occ = self._edge_reservations.get((to_pos, from_pos, t_next))
            if swap_occ is not None and swap_occ != agent_id:
                return True

        return False

    def is_cell_reserved_soon(
        self, x: int, y: int, t_from: int, t_to: int, exclude_agent_id: int
    ) -> bool:
        for t in range(t_from, t_to + 1):
            occ = self._vertex_reservations.get((x, y, t))
            if occ is not None and occ != exclude_agent_id:
                return True
        return False

    def reserve_trajectory(
        self,
        trajectory_xyt: List[Tuple[int, int, int]],
        agent_id: int,
        hold_after_steps: int = 3,
    ) -> None:
        if not trajectory_xyt:
            return

        for idx, (x, y, t) in enumerate(trajectory_xyt):
            self.reserve_vertex(x, y, t, agent_id)
            if idx > 0:
                px, py, _ = trajectory_xyt[idx - 1]
                self.reserve_edge((px, py), (x, y), t, agent_id)

        last_x, last_y, last_t = trajectory_xyt[-1]
        if hold_after_steps > 0:
            self.reserve_stationary(
                last_x, last_y, last_t + 1, last_t + hold_after_steps, agent_id
            )


def spacetime_astar(
    agent: AgentState,
    target_pos: Tuple[int, int],
    snapshot: WarehouseSnapshot,
    reservations: ReservationTable,
    start_time: int = 0,
    window_size: int = 20,
    max_expansions: int = 4500,
    cell_penalty_map: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[Tuple[int, int, int]]]:
    """
    Busqueda A* en espacio-tiempo 4D (x, y, direction, t) dentro de una ventana WHCA*.
    Retorna (acciones, trayectoria_xyt) donde trayectoria_xyt incluye el estado en start_time.
    """
    start_pos = (agent.x, agent.y)
    carrying = agent.carrying_shelf_id is not None
    horizon_t = start_time + max(1, window_size)

    start_node = (agent.x, agent.y, agent.direction, start_time)
    h0 = float(
        manhattan_distance(start_pos, target_pos)
        + min_turns_to_target(agent.direction, start_pos, target_pos)
    )

    open_heap: List[Tuple[float, float, float, int, Tuple[int, int, int, int]]] = []
    counter = 0
    heapq.heappush(open_heap, (h0, h0, 0.0, counter, start_node))

    g_best: Dict[Tuple[int, int, int, int], float] = {start_node: 0.0}
    came_from: Dict[
        Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], int]
    ] = {}

    best_partial_node = start_node
    best_partial_key = (h0, 0)  # menor heuristica, mayor avance temporal
    expansions = 0

    def _reconstruct(
        end_node: Tuple[int, int, int, int],
    ) -> Tuple[List[int], List[Tuple[int, int, int]]]:
        acts: List[int] = []
        traj: List[Tuple[int, int, int]] = [(end_node[0], end_node[1], end_node[3])]
        cur = end_node
        while cur in came_from:
            prev, act = came_from[cur]
            acts.append(act)
            traj.append((prev[0], prev[1], prev[3]))
            cur = prev
        acts.reverse()
        traj.reverse()
        return acts, traj

    while open_heap and expansions < max_expansions:
        _, h_cur, g_cur, _, node = heapq.heappop(open_heap)
        if g_cur > g_best.get(node, float("inf")) + 1e-9:
            continue

        x, y, d, t = node
        if t > start_time:
            cand_key = (h_cur, -(t - start_time))
            if cand_key < best_partial_key:
                best_partial_key = cand_key
                best_partial_node = node

        # Meta alcanzada y libre de atropello inmediato en t + 1
        if (x, y) == target_pos and t > start_time:
            if not reservations.has_conflict((x, y), (x, y), t + 1, agent.agent_id):
                return _reconstruct(node)

        if t >= horizon_t:
            return _reconstruct(node)

        expansions += 1
        t_next = t + 1

        transitions: List[Tuple[int, Tuple[int, int, int, int], float]] = []

        # 1. Avanzar (ACTION_FORWARD)
        nx, ny = forward_pos(x, y, d, snapshot.width, snapshot.height)
        if (
            (nx, ny) != (x, y)
            and is_cell_walkable(nx, ny, carrying, snapshot, start_pos)
            and not reservations.has_conflict((x, y), (nx, ny), t_next, agent.agent_id)
        ):
            extra = (
                float(cell_penalty_map[ny, nx]) if cell_penalty_map is not None else 0.0
            )
            transitions.append(
                (ACTION_FORWARD, (nx, ny, d, t_next), 1.0 + max(0.0, extra))
            )

        # 2. Giros y espera en el mismo sitio (requieren que (x, y) este libre en t_next)
        if not reservations.has_conflict((x, y), (x, y), t_next, agent.agent_id):
            stay_penalty = (
                float(cell_penalty_map[y, x]) * 0.5
                if cell_penalty_map is not None
                else 0.0
            )
            transitions.append(
                (ACTION_LEFT, (x, y, turn_left(d), t_next), 1.0 + stay_penalty)
            )
            transitions.append(
                (ACTION_RIGHT, (x, y, turn_right(d), t_next), 1.0 + stay_penalty)
            )
            noop_cost = 1.0 if (x, y) == target_pos else 1.08
            transitions.append(
                (ACTION_NOOP, (x, y, d, t_next), noop_cost + stay_penalty)
            )

        for act, nxt, step_cost in transitions:
            ng = g_cur + step_cost
            if ng + 1e-9 < g_best.get(nxt, float("inf")):
                g_best[nxt] = ng
                came_from[nxt] = (node, act)
                npos = (nxt[0], nxt[1])
                nh = float(
                    manhattan_distance(npos, target_pos)
                    + min_turns_to_target(nxt[2], npos, target_pos)
                )
                counter += 1
                heapq.heappush(open_heap, (ng + nh, nh, ng, counter, nxt))

    if best_partial_node != start_node:
        return _reconstruct(best_partial_node)
    return [], [(agent.x, agent.y, start_time)]


def find_evasion_target(
    agent: AgentState,
    snapshot: WarehouseSnapshot,
    reservations: ReservationTable,
    horizon: int = 6,
) -> Optional[Tuple[int, int]]:
    """
    Busca mediante BFS corto una casilla cercana libre de reservas futuras para
    despejar el paso cuando la casilla actual del agente ha sido reservada por otro.
    """
    start = (agent.x, agent.y)
    carrying = agent.carrying_shelf_id is not None
    visited: Set[Tuple[int, int]] = {start}
    queue = deque([(start[0], start[1], 0)])

    while queue:
        cx, cy, dist = queue.popleft()
        if dist > 0 and not reservations.is_cell_reserved_soon(
            cx, cy, 1, horizon, agent.agent_id
        ):
            # Evitar estacionarse encima de un goal
            if (cx, cy) not in snapshot.goals:
                return (cx, cy)

        if dist >= 5:
            continue

        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if (nx, ny) not in visited and is_cell_walkable(
                nx, ny, carrying, snapshot, start
            ):
                visited.add((nx, ny))
                queue.append((nx, ny, dist + 1))

    return None


def pre_reserve_unmovable_next_step(
    snapshot: WarehouseSnapshot,
    tasks: Dict[int, AgentTask],
    reservations: ReservationTable,
) -> None:
    """
    Registra en t=0 las posiciones actuales y en t=1 aquellos agentes que fisicamente
    no pueden abandonar su celda en 1 solo paso en RWARE (porque deben cargar/soltar
    o porque miran hacia un muro/estanteria bloqueante y girar toma 1 turno completo).
    """
    for ag in snapshot.agents:
        reservations.reserve_vertex(ag.x, ag.y, 0, ag.agent_id)
        task = tasks[ag.agent_id]
        if task.requires_toggle_now(ag):
            reservations.reserve_vertex(ag.x, ag.y, 1, ag.agent_id)
            reservations.reserve_edge((ag.x, ag.y), (ag.x, ag.y), 1, ag.agent_id)
            continue

        carrying = ag.carrying_shelf_id is not None
        fx, fy = forward_pos(ag.x, ag.y, ag.direction, snapshot.width, snapshot.height)
        can_step_forward = ((fx, fy) != (ag.x, ag.y)) and is_cell_walkable(
            fx, fy, carrying, snapshot, (ag.x, ag.y)
        )
        if not can_step_forward:
            reservations.reserve_vertex(ag.x, ag.y, 1, ag.agent_id)
            reservations.reserve_edge((ag.x, ag.y), (ag.x, ag.y), 1, ag.agent_id)


class CoopAStarController(BaseWarehouseController):
    """
    Controlador Cooperative A* (WHCA*) con prioridades fijas preestablecidas:
    planifica secuencialmente en orden estatico 0, 1, ..., N-1 sobre ReservationTable.
    """

    controller_id = "coop_astar"
    display_name = "Cooperative A* (Prioridades Fijas)"

    def __init__(self, window_size: int = 20, replan_interval: int = 1) -> None:
        self.window_size = window_size
        self.replan_interval = replan_interval
        self.task_allocator = TaskAllocator()
        self.reservations = ReservationTable()

    def reset(self, n_agents: int, scenario_id: str) -> None:
        self.task_allocator.reset()
        self.reservations.clear()

    def select_actions(self, snapshot: WarehouseSnapshot) -> List[int]:
        fixed_priority_order = list(range(snapshot.n_agents))
        tasks = self.task_allocator.update_tasks(
            snapshot, agent_order=fixed_priority_order
        )

        self.reservations.clear()
        pre_reserve_unmovable_next_step(snapshot, tasks, self.reservations)

        actions: List[int] = [ACTION_NOOP] * snapshot.n_agents

        for aid in fixed_priority_order:
            ag = snapshot.agents[aid]
            task = tasks[aid]

            if task.requires_toggle_now(ag):
                actions[aid] = ACTION_TOGGLE_LOAD
                self.reservations.reserve_stationary(ag.x, ag.y, 0, 3, aid)
                continue

            target = task.target_pos
            if target is None or (ag.x, ag.y) == target:
                # Si otro agente de mayor prioridad reservo esta casilla, correrse a un lado
                if self.reservations.is_cell_reserved_soon(ag.x, ag.y, 1, 5, aid):
                    evasion = find_evasion_target(ag, snapshot, self.reservations)
                    if evasion is not None:
                        target = evasion

            if target is None or (ag.x, ag.y) == target:
                actions[aid] = ACTION_NOOP
                if not self.reservations.has_conflict((ag.x, ag.y), (ag.x, ag.y), 1, aid):
                    self.reservations.reserve_stationary(ag.x, ag.y, 0, 2, aid)
                continue

            plan_actions, traj = spacetime_astar(
                agent=ag,
                target_pos=target,
                snapshot=snapshot,
                reservations=self.reservations,
                start_time=0,
                window_size=self.window_size,
            )

            # Si no hallo ruta directa (ej. pasillo estrecho bloqueado por prioridad mayor), ceder paso
            if not plan_actions:
                evasion = find_evasion_target(ag, snapshot, self.reservations)
                if evasion is not None:
                    plan_actions, traj = spacetime_astar(
                        agent=ag,
                        target_pos=evasion,
                        snapshot=snapshot,
                        reservations=self.reservations,
                        start_time=0,
                        window_size=min(10, self.window_size),
                    )

            if plan_actions:
                actions[aid] = plan_actions[0]
                self.reservations.reserve_trajectory(traj, aid, hold_after_steps=2)
            else:
                # Ultimo recurso si su celda actual fue reservada en t=1: avanzar a celda libre si mira a una
                fx, fy = forward_pos(
                    ag.x, ag.y, ag.direction, snapshot.width, snapshot.height
                )
                carrying = ag.carrying_shelf_id is not None
                if (
                    (fx, fy) != (ag.x, ag.y)
                    and is_cell_walkable(fx, fy, carrying, snapshot, (ag.x, ag.y))
                    and not self.reservations.has_conflict((ag.x, ag.y), (fx, fy), 1, aid)
                ):
                    actions[aid] = ACTION_FORWARD
                    self.reservations.reserve_trajectory(
                        [(ag.x, ag.y, 0), (fx, fy, 1)], aid, hold_after_steps=1
                    )
                else:
                    actions[aid] = ACTION_NOOP
                    if not self.reservations.has_conflict(
                        (ag.x, ag.y), (ag.x, ag.y), 1, aid
                    ):
                        self.reservations.reserve_stationary(ag.x, ag.y, 0, 2, aid)

        return actions
