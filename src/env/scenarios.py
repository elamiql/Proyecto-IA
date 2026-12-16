from dataclasses import dataclass
from typing import Dict, List, Optional

import gymnasium as gym
import rware  # noqa: F401 - registra entornos rware-*-v2 en Gymnasium
from rware.warehouse import ObservationType, RewardType, Warehouse


# Layout ASCII nativo para RWARE (10 filas x 11 columnas):
# '.' = pasillo (highway), 'X' = estanteria, 'g' = estacion de entrega (goal).
# Las filas 5 y 6 forman una pared divisoria con un puente central de 1 sola celda
# de ancho (x=5) directo hacia las metas 'g' y un paso lateral largo (x=10).
# Toda celda 'X' tiene al menos un pasillo '.' ortogonal adyacente.
NARROW_BOTTLENECK_LAYOUT = """
...........
.XX..XX.XX.
.XX..XX.XX.
.XX..XX.XX.
...........
XXXXX.XXXX.
XXXXX.XXXX.
...........
....g.g....
...........
""".strip()


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str
    title: str
    category: str
    description: str
    n_agents: int
    request_queue_size: int
    default_max_steps: int = 500
    gym_id: Optional[str] = None
    custom_layout: Optional[str] = None


SCENARIOS: Dict[str, ScenarioConfig] = {
    "normal_baja": ScenarioConfig(
        scenario_id="normal_baja",
        title="Normal Baja Congestion (Tiny 2 Robots)",
        category="normal",
        description="Bodega chica estandar con 2 robots y baja interferencia.",
        n_agents=2,
        request_queue_size=2,
        default_max_steps=500,
        gym_id="rware-tiny-2ag-v2",
    ),
    "normal_media": ScenarioConfig(
        scenario_id="normal_media",
        title="Normal Trafico Medio (Small 4 Robots)",
        category="normal",
        description="Bodega mediana con 4 robots operando en simultaneo.",
        n_agents=4,
        request_queue_size=4,
        default_max_steps=500,
        gym_id="rware-small-4ag-v2",
    ),
    "borde_saturacion": ScenarioConfig(
        scenario_id="borde_saturacion",
        title="Caso Borde Saturacion (Tiny 6 Robots)",
        category="borde",
        description="6 robots en bodega chica compitiendo por solo 2 estaciones goal.",
        n_agents=6,
        request_queue_size=6,
        default_max_steps=500,
        gym_id="rware-tiny-6ag-v2",
    ),
    "borde_pasillo_estrecho": ScenarioConfig(
        scenario_id="borde_pasillo_estrecho",
        title="Caso Borde Cuello de Botella (4 Robots)",
        category="borde",
        description="Pasillos de 1 celda y puente estrecho central hacia zona de entrega.",
        n_agents=4,
        request_queue_size=4,
        default_max_steps=500,
        custom_layout=NARROW_BOTTLENECK_LAYOUT,
    ),
}

DEFAULT_SCENARIO_ORDER: List[str] = [
    "normal_baja",
    "normal_media",
    "borde_saturacion",
    "borde_pasillo_estrecho",
]


def get_scenario_config(scenario_id: str) -> ScenarioConfig:
    if scenario_id not in SCENARIOS:
        valid = ", ".join(SCENARIOS.keys())
        raise ValueError(f"Escenario desconocido '{scenario_id}'. Opciones validas: {valid}")
    return SCENARIOS[scenario_id]


def make_rware_env(
    scenario_id: str,
    max_steps: Optional[int] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    cfg = get_scenario_config(scenario_id)
    horizon = max_steps if max_steps is not None else cfg.default_max_steps

    if cfg.custom_layout is not None:
        return Warehouse(
            shelf_columns=3,
            column_height=8,
            shelf_rows=1,
            n_agents=cfg.n_agents,
            msg_bits=0,
            sensor_range=1,
            request_queue_size=cfg.request_queue_size,
            max_inactivity_steps=None,
            max_steps=horizon,
            reward_type=RewardType.INDIVIDUAL,
            layout=cfg.custom_layout,
            observation_type=ObservationType.FLATTENED,
            render_mode=render_mode,
        )

    assert cfg.gym_id is not None
    env = gym.make(
        cfg.gym_id,
        max_steps=horizon,
        render_mode=render_mode,
        disable_env_checker=True,
    )
    return env
