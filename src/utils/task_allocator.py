from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Set, Tuple

from src.env.rware_wrapper import AgentState, ShelfState, WarehouseSnapshot
from src.utils.pathfinding import manhattan_distance


class MissionStage(str, Enum):
    IDLE = "IDLE"
    TO_SHELF = "TO_SHELF"
    TO_GOAL = "TO_GOAL"
    TO_RETURN = "TO_RETURN"


@dataclass
class AgentTask:
    agent_id: int
    stage: MissionStage
    target_pos: Optional[Tuple[int, int]]
    target_shelf_id: Optional[int]
    started_step: int

    def requires_toggle_now(self, agent: AgentState) -> bool:
        if self.target_pos is None:
            return False
        at_target = (agent.x, agent.y) == self.target_pos
        if not at_target:
            return False
        if self.stage == MissionStage.TO_SHELF and agent.carrying_shelf_id is None:
            return True
        if self.stage == MissionStage.TO_RETURN and agent.carrying_shelf_id is not None:
            return True
        return False


class TaskAllocator:
    """Administra la asignacion sin duplicados de pedidos, metas y celdas de retorno."""

    def __init__(self) -> None:
        self._tasks: Dict[int, AgentTask] = {}
        # Guarda la casilla original de cada estanteria al ser recogida como candidata natural de retorno
        self._shelf_origin: Dict[int, Tuple[int, int]] = {}

    def reset(self) -> None:
        self._tasks.clear()
        self._shelf_origin.clear()

    @property
    def tasks(self) -> Dict[int, AgentTask]:
        return self._tasks

    def update_tasks(
        self,
        snapshot: WarehouseSnapshot,
        agent_order: Optional[List[int]] = None,
        shelf_scorer: Optional[
            Callable[[AgentState, ShelfState, WarehouseSnapshot], float]
        ] = None,
        goal_scorer: Optional[
            Callable[[AgentState, Tuple[int, int], WarehouseSnapshot], float]
        ] = None,
        return_scorer: Optional[
            Callable[[AgentState, Tuple[int, int], WarehouseSnapshot], float]
        ] = None,
    ) -> Dict[int, AgentTask]:
        for s in snapshot.shelves:
            if not s.is_carried and s.shelf_id not in self._shelf_origin:
                self._shelf_origin[s.shelf_id] = (s.x, s.y)

        order = (
            list(agent_order)
            if agent_order is not None
            else list(range(snapshot.n_agents))
        )

        requested_by_id: Dict[int, ShelfState] = {
            s.shelf_id: s for s in snapshot.requested_shelves if not s.is_carried
        }
        empty_cells_set: Set[Tuple[int, int]] = set(snapshot.empty_storage_cells)

        claimed_shelves: Set[int] = set()
        claimed_returns: Set[Tuple[int, int]] = set()
        goal_counts: Dict[Tuple[int, int], int] = {g: 0 for g in snapshot.goals}

        # Primera pasada: validar y conservar misiones vigentes que siguen siendo coherentes
        for ag in snapshot.agents:
            prev = self._tasks.get(ag.agent_id)
            if prev is None:
                self._tasks[ag.agent_id] = AgentTask(
                    agent_id=ag.agent_id,
                    stage=MissionStage.IDLE,
                    target_pos=None,
                    target_shelf_id=None,
                    started_step=snapshot.step_idx,
                )
                continue

            if ag.carrying_shelf_id is None:
                # Si venia de devolver una estanteria y ya no la carga, completo el ciclo
                if prev.stage != MissionStage.TO_SHELF:
                    self._tasks[ag.agent_id] = AgentTask(
                        agent_id=ag.agent_id,
                        stage=MissionStage.IDLE,
                        target_pos=None,
                        target_shelf_id=None,
                        started_step=snapshot.step_idx,
                    )
                else:
                    # Sigue yendo a recoger: verificar que el pedido siga disponible en su sitio
                    sid = prev.target_shelf_id
                    if sid is not None and sid in requested_by_id:
                        shelf = requested_by_id[sid]
                        prev.target_pos = (shelf.x, shelf.y)
                        claimed_shelves.add(sid)
                    else:
                        self._tasks[ag.agent_id] = AgentTask(
                            agent_id=ag.agent_id,
                            stage=MissionStage.IDLE,
                            target_pos=None,
                            target_shelf_id=None,
                            started_step=snapshot.step_idx,
                        )

            elif ag.carrying_requested_shelf:
                # Lleva una estanteria solicitada: debe ir a un goal
                if prev.stage == MissionStage.TO_GOAL and prev.target_pos in snapshot.goals:
                    if goal_scorer is None:
                        goal_counts[prev.target_pos] = goal_counts.get(prev.target_pos, 0) + 1
                    else:
                        # Permitir reevaluar goal dinamicamente si se provee goal_scorer
                        prev.target_pos = None
                else:
                    self._tasks[ag.agent_id] = AgentTask(
                        agent_id=ag.agent_id,
                        stage=MissionStage.TO_GOAL,
                        target_pos=None,
                        target_shelf_id=ag.carrying_shelf_id,
                        started_step=prev.started_step,
                    )

            else:
                # Lleva una estanteria que YA NO esta solicitada (recien entregada): devolverla
                if (
                    prev.stage == MissionStage.TO_RETURN
                    and prev.target_pos is not None
                    and prev.target_pos in empty_cells_set
                    and prev.target_pos not in claimed_returns
                ):
                    claimed_returns.add(prev.target_pos)
                else:
                    self._tasks[ag.agent_id] = AgentTask(
                        agent_id=ag.agent_id,
                        stage=MissionStage.TO_RETURN,
                        target_pos=None,
                        target_shelf_id=ag.carrying_shelf_id,
                        started_step=snapshot.step_idx,
                    )

        # Segunda pasada en el orden de prioridad solicitado: asignar objetivos faltantes
        for aid in order:
            ag = snapshot.agents[aid]
            task = self._tasks[aid]

            if ag.carrying_shelf_id is None and task.stage == MissionStage.IDLE:
                candidates = [
                    s
                    for sid, s in requested_by_id.items()
                    if sid not in claimed_shelves
                ]
                if candidates:
                    if shelf_scorer is not None:
                        best_shelf = max(
                            candidates, key=lambda s: shelf_scorer(ag, s, snapshot)
                        )
                    else:
                        best_shelf = min(
                            candidates,
                            key=lambda s: manhattan_distance((ag.x, ag.y), (s.x, s.y)),
                        )
                    claimed_shelves.add(best_shelf.shelf_id)
                    self._shelf_origin[best_shelf.shelf_id] = (best_shelf.x, best_shelf.y)
                    self._tasks[aid] = AgentTask(
                        agent_id=aid,
                        stage=MissionStage.TO_SHELF,
                        target_pos=(best_shelf.x, best_shelf.y),
                        target_shelf_id=best_shelf.shelf_id,
                        started_step=snapshot.step_idx,
                    )

            elif ag.carrying_requested_shelf and task.target_pos is None:
                if goal_scorer is not None:
                    best_goal = max(
                        snapshot.goals, key=lambda g: goal_scorer(ag, g, snapshot)
                    )
                else:
                    # Balancea distancia Manhattan y cuantos robots ya van al mismo goal
                    best_goal = min(
                        snapshot.goals,
                        key=lambda g: manhattan_distance((ag.x, ag.y), g)
                        + 2 * goal_counts.get(g, 0),
                    )
                goal_counts[best_goal] = goal_counts.get(best_goal, 0) + 1
                self._tasks[aid] = AgentTask(
                    agent_id=aid,
                    stage=MissionStage.TO_GOAL,
                    target_pos=best_goal,
                    target_shelf_id=ag.carrying_shelf_id,
                    started_step=task.started_step,
                )

            elif (
                ag.carrying_shelf_id is not None
                and not ag.carrying_requested_shelf
                and task.target_pos is None
            ):
                available_cells = [
                    c for c in snapshot.empty_storage_cells if c not in claimed_returns
                ]
                if available_cells:
                    if return_scorer is not None:
                        best_cell = max(
                            available_cells,
                            key=lambda c: return_scorer(ag, c, snapshot),
                        )
                    else:
                        # Preferir celdas vacias cercanas al robot pero no pegadas a goals si hay empate
                        best_cell = min(
                            available_cells,
                            key=lambda c: (
                                manhattan_distance((ag.x, ag.y), c),
                                -min(manhattan_distance(c, g) for g in snapshot.goals),
                            ),
                        )
                    claimed_returns.add(best_cell)
                    self._tasks[aid] = AgentTask(
                        agent_id=aid,
                        stage=MissionStage.TO_RETURN,
                        target_pos=best_cell,
                        target_shelf_id=ag.carrying_shelf_id,
                        started_step=snapshot.step_idx,
                    )

        return dict(self._tasks)
