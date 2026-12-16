from src.utils.pathfinding import is_cell_walkable

from dataclasses import dataclass

import numpy as np

from src.env.rware_wrapper import ACTION_FORWARD, ACTION_LEFT, ACTION_RIGHT
from src.utils.pathfinding import (
    manhattan_distance,
    forward_pos,
    turn_left,
    turn_right,
    astar_single_agent
)
from src.utils.task_allocator import MissionStage, TaskAllocator

from src.agents.base_controller import BaseWarehouseController

from src.agents.coop_astar import (
    ReservationTable,
    spacetime_astar,
    find_evasion_target,
    pre_reserve_unmovable_next_step
)

from src.env.rware_wrapper import (
    ACTION_NOOP,
    ACTION_TOGGLE_LOAD
)

@dataclass
class UtilityWeights:
    """Define los pesos utilizados para calcular la utilidad de los agentes."""
    w_distance: float = 2.0
    w_wait: float = 1.5
    w_congestion: float = 1.2
    w_impact: float = 3.0
    w_carrying_bonus: float = 2.5
    route_congestion_penalty: float = 1.5


def compute_congestion_map(snapshot):
    """Calcula el mapa de congestión según la posición de los agentes y las características del entorno."""
    congestion = np.zeros(
        (snapshot.height, snapshot.width), dtype=np.float32
    )

    # Recorremos el mapa para calcular la congestión que genera cada agente
    for agent in snapshot.agents:
        for y in range(snapshot.height):
            for x in range(snapshot.width):
                distance = manhattan_distance(
                    (agent.x, agent.y), (x, y)
                )

                # Si el agente se encuentra esperando, se aplica una mayor penalización
                if distance == 0:
                    if agent.wait_steps > 0:
                        congestion[y, x] += 3.0
                    else:
                        congestion[y, x] += 2.0
                # La congestión disminuye según la distancia al agente
                elif distance == 1:
                    congestion[y, x] += 1.0
                elif distance == 2:
                    congestion[y, x] += 0.4

    # Revisar las vías principales y las casillas cercanas a los objetivos
    for y in range(snapshot.height):
        for x in range(snapshot.width):
            if snapshot.highways[y, x] == 1:
                neighbors = 0

                # Contar las casillas adyacentes que pertenecen a una vía principal
                for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                    nx = x + dx
                    ny = y + dy

                    if 0 <= nx < snapshot.width and 0 <= ny < snapshot.height:
                        if snapshot.highways[ny, nx] == 1:
                            neighbors += 1

                # Aumentar la congestión en vías con pocas conexiones
                if neighbors <= 2:
                    congestion[y, x] *= 1.5

            # Aumentar la congestión en las casillas cercanas a algún objetivo
            for goal in snapshot.goals:
                if manhattan_distance((x, y), goal) <= 1:
                    congestion[y, x] *= 1.3
                    break

    return congestion

def route_congestion(agent, target, snapshot, congestion):
    """Calcula la congestión promedio de la ruta del agente hacia su objetivo."""
    if target is None:
        return 0.0

    # Obtener las acciones necesarias para llegar al objetivo mediante A*
    actions = astar_single_agent(agent, target, snapshot)

    x = agent.x
    y = agent.y
    direction = agent.direction
    values = []

    # Simular las acciones del agente para obtener la congestión de las casillas recorridas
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

    # Si no se recorrieron casillas, se utiliza la congestión del objetivo
    if not values:
        return float(congestion[target[1], target[0]])

    return float(np.mean(values))


def compute_utility(agent, task, snapshot, congestion, weights):
    """Calcula la utilidad del agente según su tarea y el estado del entorno."""
    position = (agent.x, agent.y)

    distance_score = 0.0

    # Calcular la puntuación según la distancia del agente a su objetivo
    if task.target_pos is not None:
        distance = manhattan_distance(position, task.target_pos)
        max_distance = snapshot.width + snapshot.height
        distance_score = 1.0 - distance / max_distance

    # Aumentar la prioridad del agente según su tiempo de espera
    wait_score = min(1.5, agent.wait_steps / 6.0)

    if agent.was_blocked:
        wait_score += 0.5

    # Obtener la congestión promedio de la ruta hacia el objetivo
    congestion_score = route_congestion(
        agent, task.target_pos, snapshot, congestion
    )

    impact_score = 0.0

    # Aumentar la prioridad si el agente se encuentra ocupando un objetivo
    if position in snapshot.goals:
        impact_score += 1.0

    # Revisar si la posición del agente se encuentra frente a otros agentes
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

    # Aplicar una bonificación según la etapa de la misión del agente
    if task.stage == MissionStage.TO_GOAL:
        bonus = weights.w_carrying_bonus

    elif task.stage == MissionStage.TO_RETURN:
        if position in snapshot.goals:
            bonus = weights.w_carrying_bonus

    # Calcular la utilidad utilizando las puntuaciones y sus respectivos pesos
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

    # Calcular la utilidad de cada agente según su tarea asignada
    for agent in snapshot.agents:
        utilities[agent.agent_id] = compute_utility(
            agent,
            tasks[agent.agent_id],
            snapshot,
            congestion,
            weights
        )

    # Ordenar los agentes de mayor a menor utilidad
    priority_order = sorted(
        utilities,
        key=utilities.get,
        reverse=True
    )

    return priority_order


def target_score(agent, target, snapshot, congestion, weights):
    """Calcula la puntuación de un objetivo según su distancia y congestión."""
    distance = manhattan_distance(
        (agent.x, agent.y), target
    )

    # Obtener la congestión del objetivo y de la ruta hacia él
    target_congestion = congestion[target[1], target[0]]

    path_congestion = route_congestion(
        agent, target, snapshot, congestion
    )

    # Penalizar los objetivos más alejados y las rutas con mayor congestión
    score = (
        -distance
        - weights.w_congestion * target_congestion
        - weights.w_congestion * path_congestion
    )

    return float(score)

def assign_tasks(allocator, snapshot, congestion, weights):
    """Asigna las tareas según la distancia y congestión de los objetivos."""

    # Evaluar las estanterías según su posición
    def shelf_scorer(agent, shelf, state):
        return target_score(
            agent, (shelf.x, shelf.y),
            state, congestion, weights
        )

    # Evaluar los puntos de entrega
    def goal_scorer(agent, goal, state):
        score = target_score(
            agent, goal, state, congestion, weights
        )

        # Penalizar los puntos de entrega asignados a otros agentes
        for task in allocator.tasks.values():
            if task.agent_id != agent.agent_id:
                if task.stage == MissionStage.TO_GOAL:
                    if task.target_pos == goal:
                        score -= 2.0


        return score

    # Evaluar las posiciones de retorno de las estanterías
    def return_scorer(agent, target, state):
        return target_score(
            agent, target, state, congestion, weights
        )

    # Actualizar las tareas utilizando las funciones de puntuación
    return allocator.update_tasks(
        snapshot,
        shelf_scorer=shelf_scorer,
        goal_scorer=goal_scorer,
        return_scorer=return_scorer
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

    def reset(self, n_agents, scenario_id):
        """Reinicia las tareas y las reservas del controlador."""
        self.task_allocator.reset()
        self.reservations.clear()

    def select_actions(self, snapshot):
        """Selecciona las acciones de los agentes según su utilidad y las rutas disponibles."""
        # Calcular la congestión actual del mapa
        congestion = compute_congestion_map(snapshot)

        # Actualizar las tareas de los agentes según la congestión
        tasks = assign_tasks(
            self.task_allocator,
            snapshot,
            congestion,
            self.weights
        )

        # Obtener el orden en que se planificarán las rutas de los agentes
        priority_order = compute_priority_order(
            snapshot,
            tasks,
            congestion,
            self.weights
        )

        # Normalizar la congestión para utilizarla como penalización en A*
        penalty_map = (
            congestion / max(1.0, float(congestion.max()))
        ) * self.weights.route_congestion_penalty

        self.reservations.clear()

        # Reservar las posiciones de los agentes que no pueden moverse en el siguiente paso
        pre_reserve_unmovable_next_step(
            snapshot, tasks, self.reservations
        )

        # Inicializar las acciones de todos los agentes sin movimiento
        actions = [ACTION_NOOP] * snapshot.n_agents

        # Planificar las rutas siguiendo el orden de prioridad
        for aid in priority_order:
            agent = snapshot.agents[aid]
            task = tasks[aid]
            position = (agent.x, agent.y)

            # Si el agente debe recoger o dejar una estantería, reservar su posición
            if task.requires_toggle_now(agent):
                actions[aid] = ACTION_TOGGLE_LOAD

                self.reservations.reserve_stationary(
                    agent.x, agent.y, 0, 3, aid
                )
                continue

            target = task.target_pos

            # Buscar una casilla de evasión si el agente ocupa una posición reservada próximamente
            if target is None or target == position:
                if self.reservations.is_cell_reserved_soon(
                    agent.x, agent.y, 1, 5, aid
                ):
                    target = find_evasion_target(
                        agent, snapshot, self.reservations
                    )

            plan = []
            trajectory = []

            # Buscar una ruta mediante A* espacio-temporal considerando las reservas y la congestión
            if target is not None and target != position:
                plan, trajectory = spacetime_astar(
                    agent,
                    target,
                    snapshot,
                    self.reservations,
                    window_size=self.window_size,
                    cell_penalty_map=penalty_map
                )

            # Buscar una ruta de evasión si no hay un plan o el agente sigue esperando
            if not plan or (
                plan[0] == ACTION_NOOP
                and agent.wait_steps >= 3
            ):
                evasion = find_evasion_target(
                    agent, snapshot, self.reservations
                )

                if evasion is not None:
                    evasion_plan, evasion_trajectory = spacetime_astar(
                        agent,
                        evasion,
                        snapshot,
                        self.reservations,
                        window_size=min(10, self.window_size),
                        cell_penalty_map=penalty_map
                    )

                    # Reemplazar el plan original si se encontró una ruta de evasión
                    if evasion_plan:
                        plan = evasion_plan
                        trajectory = evasion_trajectory

            # Ejecutar la primera acción del plan y reservar la trayectoria
            if plan:
                actions[aid] = plan[0]

                self.reservations.reserve_trajectory(
                    trajectory, aid, hold_after_steps=2
                )
            else:
                # Si no hay un plan, comprobar si el agente puede avanzar
                fx, fy = forward_pos(
                    agent.x, agent.y, agent.direction,
                    snapshot.width, snapshot.height
                )

                carrying = agent.carrying_shelf_id is not None

                # Avanzar si la casilla es transitable y no presenta conflictos con las reservas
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
                        hold_after_steps=1
                    )

                # Si no puede avanzar, reservar su posición si no existe un conflicto
                elif not self.reservations.has_conflict(
                    position, position, 1, aid
                ):
                    self.reservations.reserve_stationary(
                        agent.x, agent.y, 0, 2, aid
                    )

        return actions