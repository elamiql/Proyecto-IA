from abc import ABC, abstractmethod
from typing import List

from src.env.rware_wrapper import WarehouseSnapshot


class BaseWarehouseController(ABC):
    """Interfaz comun para todos los controladores multi-agente del proyecto."""

    controller_id: str = "base"
    display_name: str = "Base Controller"

    @abstractmethod
    def reset(self, n_agents: int, scenario_id: str) -> None:
        """Reinicia el estado interno del controlador al comenzar un episodio."""

    @abstractmethod
    def select_actions(self, snapshot: WarehouseSnapshot) -> List[int]:
        """Retorna una accion discreta en {0, 1, 2, 3, 4} para cada agente."""
