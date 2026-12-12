from typing import List

from src.agents.base_controller import BaseWarehouseController
from src.env.rware_wrapper import (
    ACTION_NOOP,
    ACTION_TOGGLE_LOAD,
    WarehouseSnapshot,
)
from src.utils.pathfinding import astar_single_agent
from src.utils.task_allocator import TaskAllocator


class GreedyAStarController(BaseWarehouseController):
    """
    Baseline de referencia sin coordinacion multi-agente:
    cada robot planifica su ruta individual con A* ignorando las rutas futuras
    de los demas robots (sin tabla de reservas espacio-temporales).
    """

    controller_id = "greedy_astar"
    display_name = "A* Individual (Sin Coordinacion)"

    def __init__(self) -> None:
        self.task_allocator = TaskAllocator()

    def reset(self, n_agents: int, scenario_id: str) -> None:
        self.task_allocator.reset()

    def select_actions(self, snapshot: WarehouseSnapshot) -> List[int]:
        tasks = self.task_allocator.update_tasks(snapshot)
        actions: List[int] = [ACTION_NOOP] * snapshot.n_agents

        for ag in snapshot.agents:
            task = tasks[ag.agent_id]
            if task.requires_toggle_now(ag):
                actions[ag.agent_id] = ACTION_TOGGLE_LOAD
                continue

            if task.target_pos is None:
                actions[ag.agent_id] = ACTION_NOOP
                continue

            plan = astar_single_agent(
                agent=ag,
                target_pos=task.target_pos,
                snapshot=snapshot,
                treat_other_agents_as_obstacles=False,
            )
            actions[ag.agent_id] = plan[0] if plan else ACTION_NOOP

        return actions
