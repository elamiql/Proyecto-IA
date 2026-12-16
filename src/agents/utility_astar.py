from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from src.agents.base_controller import BaseWarehouseController
from src.agents.coop_astar import (
    ReservationTable,
    find_evasion_target,
    pre_reserve_unmovable_next_step,
    spacetime_astar,
)
from src.env.rware_wrapper import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_TOGGLE_LOAD,
)
from src.utils.pathfinding import (
    astar_single_agent,
    forward_pos,
    is_cell_walkable,
    manhattan_distance,
    turn_left,
    turn_right,
)
from src.utils.task_allocator import MissionStage, TaskAllocator


@dataclass
class UtilityWeights:
    """Define los pesos utilizados para calcular la utilidad de los agentes."""
    w_distance: float = 2.0
    w_wait: float = 1.5
    w_congestion: float = 1.2
    w_impact: float = 3.0
    w_carrying_bonus: float = 2.5
    route_congestion_penalty: float = 1.5
    goal_hysteresis_bonus: float = 2.5


def compute_congestion_map(snapshot):
    """Calcula el mapa de congestión según la posición de los agentes y las características del entorno."""
    congestion = np.zeros(
        (snapshot.height, snapshot.width), dtype=np.float32
    )

    # Difusión local (radio Manhattan <= 2) alrededor de cada agente
    for agent in snapshot.agents:
        y_min = max(0, agent.y - 2)
        y_max = min(snapshot.height, agent.y + 3)
        x_min = max(0, agent.x - 2)
        x_max = min(snapshot.width, agent.x + 3)
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                distance = abs(agent.x - x) + abs(agent.y - y)
                if distance == 0:
                    congestion[y, x] += 3.0 if agent.wait_steps > 0 else 2.0
                elif distance == 1:
                    congestion[y, x] += 1.0
                elif distance == 2:
                    congestion[y, x] += 0.4

    # Revisar las vías principales y las casillas cercanas a los objetivos
    for y in range(snapshot.height):
        for x in range(snapshot.width):
            if congestion[y, x] == 0.0:
                continue
            if snapshot.highways[y, x] == 1:
                neighbors = 0
                for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                    nx = x + dx
                    ny = y + dy
                    if 0 <= nx < snapshot.width and 0 <= ny < snapshot.height:
                        if snapshot.highways[ny, nx] == 1:
                            neighbors += 1
                if neighbors <= 2:
                    congestion[y, x] *= 1.5

            for goal in snapshot.goals:
                if manhattan_distance((x, y), goal) <= 1:
                    congestion[y, x] *= 1.3
                    break

    return congestion


def route_congestion(agent, target, snapshot, congestion):
    """Calcula la congestión promedio de la ruta del agente hacia su objetivo."""
    if target is None:
        return 0.0

    actions = astar_single_agent(agent, target, snapshot)

    x = agent.x
    y = agent.y
    direction = agent.direction
    values = []

    for action in actions:
        if action == ACTION_FORWARD:
            x, y = forward_pos(
                x, y, direction, snapshot.width, snapshot.height
            )
            values.append(congestion[y, x])
        elif action == ACTION_LEFT:
            direction = turn_left(direction)
        elif action == ACTION_RIGHT:
            direction = turn_right(direction)

    if not values:
        return float(congestion[target[1], target[0]])

    return float(np.mean(values))


def compute_utility(agent, task, snapshot, congestion, weights):
    """Calcula la utilidad del agente según su tarea y el estado del entorno."""
    position = (agent.x, agent.y)

    distance_score = 0.0
    if task.target_pos is not None:
        distance = manhattan_distance(position, task.target_pos)
        max_distance = snapshot.width + snapshot.height
        distance_score = 1.0 - distance / max_distance

    wait_score = min(1.5, agent.wait_steps / 6.0)
    if agent.was_blocked:
        wait_score += 0.5

    congestion_score = route_congestion(
        agent, task.target_pos, snapshot, congestion
    )

    impact_score = 0.0
    if position in snapshot.goals:
        impact_score += 1.0

    for other in snapshot.agents:
        if other.agent_id == agent.agent_id:
            continue
        front = forward_pos(
            other.x, other.y, other.direction,
            snapshot.width, snapshot.height
        )
        if front == position:
            impact_score += 1.0

    bonus = 0.0
    if task.stage == MissionStage.TO_GOAL:
        bonus = weights.w_carrying_bonus
    elif task.stage == MissionStage.TO_RETURN and position in snapshot.goals:
        bonus = weights.w_carrying_bonus

    utility = (
        weights.w_distance * distance_score
        + weights.w_wait * wait_score
        - weights.w_congestion * congestion_score
        + weights.w_impact * impact_score
        + bonus
    )
    return utility


def compute_priority_order(snapshot, tasks, congestion, weights):
    """Determina el orden de prioridad de los agentes según su utilidad."""
    utilities = {}
    for agent in snapshot.agents:
        utilities[agent.agent_id] = compute_utility(
            agent,
            tasks[agent.agent_id],
            snapshot,
            congestion,
            weights,
        )

    return sorted(utilities, key=utilities.get, reverse=True)


def target_score(agent, target, snapshot, congestion, weights):
    """Calcula la puntuación de un objetivo según su distancia y congestión."""
    distance = manhattan_distance((agent.x, agent.y), target)
    target_congestion = congestion[target[1], target[0]]
    path_congestion = route_congestion(agent, target, snapshot, congestion)

    score = (
        -distance
        - weights.w_congestion * target_congestion
        - weights.w_congestion * path_congestion
    )
    return float(score)


def assign_tasks(
    allocator: TaskAllocator,
    snapshot,
    congestion: np.ndarray,
    weights: UtilityWeights,
    last_goals: Optional[Dict[int, Tuple[int, int]]] = None,
):
    """Asigna las tareas según distancia, congestión e histéresis de meta."""

    def shelf_scorer(agent, shelf, state):
        return target_score(agent, (shelf.x, shelf.y), state, congestion, weights)

    def goal_scorer(agent, goal, state):
        score = target_score(agent, goal, state, congestion, weights)

        # Histéresis: bonifica conservar la meta elegida en el paso anterior para evitar oscilaciones
        if last_goals is not None and last_goals.get(agent.agent_id) == goal:
            score += weights.goal_hysteresis_bonus

        # Penalizar los puntos de entrega asignados a otros agentes
        for task in allocator.tasks.values():
            if task.agent_id != agent.agent_id:
                if task.stage == MissionStage.TO_GOAL and task.target_pos == goal:
                    score -= 2.0

        return score

    def return_scorer(agent, target, state):
        return target_score(agent, target, state, congestion, weights)

    return allocator.update_tasks(
        snapshot,
        shelf_scorer=shelf_scorer,
        goal_scorer=goal_scorer,
        return_scorer=return_scorer,
    )


class UtilityAStarController(BaseWarehouseController):
    """Controlador A* cooperativo con prioridades dinámicas basadas en utilidad."""
    controller_id = "utility_astar"
    display_name = "Agentes Basados en Utilidad (Prioridades Dinámicas)"

    def __init__(self, weights=None, window_size=20):
        """Inicializa los pesos, el asignador de tareas y la tabla de reservas."""
        self.weights = weights if weights is not None else UtilityWeights()
        self.window_size = window_size
        self.task_allocator = TaskAllocator()
        self.reservations = ReservationTable()
        self._last_goals: Dict[int, Tuple[int, int]] = {}

    def reset(self, n_agents, scenario_id):
        """Reinicia las tareas y las reservas del controlador."""
        self.task_allocator.reset()
        self.reservations.clear()
        self._last_goals.clear()

    def select_actions(self, snapshot):
        """Selecciona las acciones de los agentes según su utilidad y las rutas disponibles."""
        congestion = compute_congestion_map(snapshot)

        tasks = assign_tasks(
            self.task_allocator,
            snapshot,
            congestion,
            self.weights,
            last_goals=self._last_goals,
        )

        # Actualizar memoria de meta activa para histéresis en el siguiente paso
        for aid, task in tasks.items():
            if task.stage == MissionStage.TO_GOAL and task.target_pos is not None:
                self._last_goals[aid] = task.target_pos
            else:
                self._last_goals.pop(aid, None)

        priority_order = compute_priority_order(
            snapshot, tasks, congestion, self.weights
        )

        penalty_map = (
            congestion / max(1.0, float(congestion.max()))
        ) * self.weights.route_congestion_penalty

        self.reservations.clear()
        pre_reserve_unmovable_next_step(snapshot, tasks, self.reservations)

        actions = [ACTION_NOOP] * snapshot.n_agents

        for aid in priority_order:
            agent = snapshot.agents[aid]
            task = tasks[aid]
            position = (agent.x, agent.y)

            if task.requires_toggle_now(agent):
                actions[aid] = ACTION_TOGGLE_LOAD
                self.reservations.reserve_stationary(agent.x, agent.y, 0, 3, aid)
                continue

            target = task.target_pos

            if target is None or target == position:
                if self.reservations.is_cell_reserved_soon(
                    agent.x, agent.y, 1, 5, aid
                ):
                    target = find_evasion_target(agent, snapshot, self.reservations)

            plan = []
            trajectory = []

            if target is not None and target != position:
                plan, trajectory = spacetime_astar(
                    agent,
                    target,
                    snapshot,
                    self.reservations,
                    window_size=self.window_size,
                    cell_penalty_map=penalty_map,
                )

            if not plan or (plan[0] == ACTION_NOOP and agent.wait_steps >= 3):
                evasion = find_evasion_target(agent, snapshot, self.reservations)
                if evasion is not None:
                    evasion_plan, evasion_trajectory = spacetime_astar(
                        agent,
                        evasion,
                        snapshot,
                        self.reservations,
                        window_size=min(10, self.window_size),
                        cell_penalty_map=penalty_map,
                    )
                    if evasion_plan:
                        plan = evasion_plan
                        trajectory = evasion_trajectory

            if plan:
                actions[aid] = plan[0]
                self.reservations.reserve_trajectory(
                    trajectory, aid, hold_after_steps=2
                )
            else:
                fx, fy = forward_pos(
                    agent.x, agent.y, agent.direction,
                    snapshot.width, snapshot.height
                )
                carrying = agent.carrying_shelf_id is not None

                if (
                    (fx, fy) != position
                    and is_cell_walkable(fx, fy, carrying, snapshot, position)
                    and not self.reservations.has_conflict(
                        position, (fx, fy), 1, aid
                    )
                ):
                    actions[aid] = ACTION_FORWARD
                    self.reservations.reserve_trajectory(
                        [(agent.x, agent.y, 0), (fx, fy, 1)],
                        aid,
                        hold_after_steps=1,
                    )
                elif not self.reservations.has_conflict(
                    position, position, 1, aid
                ):
                    self.reservations.reserve_stationary(
                        agent.x, agent.y, 0, 2, aid
                    )

        return actions