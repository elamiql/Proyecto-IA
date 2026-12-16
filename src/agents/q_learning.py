from __future__ import annotations
 
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
 
import numpy as np
 
from src.agents.base_controller import BaseWarehouseController
from src.env.rware_wrapper import (
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_TOGGLE_LOAD,
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    WarehouseSnapshot,
)
from src.utils.pathfinding import (
    forward_pos,
    is_cell_walkable,
    manhattan_distance,
    turn_left,
    turn_right,
)
from src.utils.task_allocator import TaskAllocator
 
DEFAULT_Q_TABLE_PATH = Path("results/models/q_table.npy")
  
ACTIONS = [ACTION_FORWARD, ACTION_LEFT, ACTION_RIGHT, ACTION_NOOP]
A_FWD, A_LEFT, A_RIGHT, A_NOOP = range(4)
N_ACTIONS = 4

# Las distancias al objetivo se recortan a ±3 celdas
_CLIP = 3
_N_BUCKETS = 2 * _CLIP + 1                    # ambos sentidos mas 0
N_STATES = _N_BUCKETS * _N_BUCKETS * 2 ** 5   # 1568

# Parámetros de la recompensa 
STEP_COST = -0.05        
WAIT_PENALTY = -0.10    
BLOCK_PENALTY = -1.00    
PROGRESS_REWARD = 0.50   
ARRIVAL_BONUS = 3.00     
 
# Si un agente lleva este número de pasos sin moverse, se fuerza aleatoriedad
STUCK_LIMIT = 6
 
# Vector de movimiento (x, y) de cada orientación en
_HEADING = {
    DIR_UP: (0, -1),
    DIR_DOWN: (0, 1),
    DIR_LEFT: (-1, 0),
    DIR_RIGHT: (1, 0),
}
 
 
def _heading_vector(direction: int) -> Tuple[int, int]:
    #Vector unitario (x, y) hacia donde mira una orientación.
    return _HEADING[direction]
 
# Codificación del estado
def encode_state(f, l, front_free, left_free, right_free, front_agent, carrying) -> int:
    #Convierte las observaciones del agente en un índice único de fila de la tabla Q.
 
    #Primero dos dígitos de base 7 (f y l) yluego cinco dígitos binarios (las banderas).
    
    # Recortar a ±3 y desplazar a 0..6 para usarlos como dígitos
    fb = int(np.clip(f, -_CLIP, _CLIP)) + _CLIP
    lb = int(np.clip(l, -_CLIP, _CLIP)) + _CLIP
    idx = fb * _N_BUCKETS + lb
    # Añadir cada bandera como un bit al final
    for flag in (front_free, left_free, right_free, front_agent, carrying):
        idx = idx * 2 + int(bool(flag))
    return idx
 
 
def decode_state(idx: int):
    #Del índice recupera cada componente.

    flags = []
    for _ in range(5):                 # los bits salen en orden inverso al que se agregaron
        flags.append(idx % 2)
        idx //= 2
    carrying, front_agent, right_free, left_free, front_free = flags
    lb = idx % _N_BUCKETS
    fb = idx // _N_BUCKETS
    return fb - _CLIP, lb - _CLIP, front_free, left_free, right_free, front_agent, carrying
 
 
def heuristic_prior() -> np.ndarray:
    # Valores Q iniciales con sentido común (en vez de ceros).
 
    q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float32)
    for s in range(N_STATES):
        f, l, front_free, _, _, front_agent, _ = decode_state(s)
        can_fwd = bool(front_free) and not front_agent
 
        if f > 0 and can_fwd:
            # avanzar.
            q[s, A_FWD] = 0.5
        else:
            # el objetivo está detrás/al costado o hay bloqueo.
            q[s, A_FWD] = -0.5 if f <= 0 else -0.3
            # Girar hacia el lado donde está el objetivo.
            if l > 0:
                q[s, A_LEFT] = 0.4
            elif l < 0:
                q[s, A_RIGHT] = 0.4
            else:
                # Justo detrás o bloqueado de frente
                q[s, A_LEFT] = q[s, A_RIGHT] = 0.2
 
        # Ceder paso
        q[s, A_NOOP] = 0.0 if front_agent else -0.3
    return q

# Controlador

class QLearningController(BaseWarehouseController):

 
    controller_id = "q_learning"
    display_name = "Q-learning (tabular)"
 
    def __init__(
        self,
        q_table_path: Union[str, Path] = DEFAULT_Q_TABLE_PATH,
        training: bool = False,
        load_table: bool = True,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.30,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.995,
        seed: int = 0,
    ) -> None:
        self.q_table_path = Path(q_table_path)
        self.training = training              # True: explora y aprende; False: solo explota
        self.alpha = alpha                    # tasa de aprendizaje
        self.gamma = gamma                    # factor de descuento
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)    # semilla fija
 
        self.task_allocator = TaskAllocator()
        self.q = heuristic_prior()            # tabla inicial: heurística
        self.table_loaded = False
        if load_table and self.q_table_path.exists():
            table = np.load(self.q_table_path)
            if table.shape == self.q.shape:   # solo se acepta si tiene las dimensiones esperadas
                self.q = table.astype(np.float32)
                self.table_loaded = True
            else:
                print(f"[Q-learning] Tabla incompatible en {self.q_table_path} "
                      f"({table.shape}); se ignora.")
        if not training and not self.table_loaded:
            print("[Q-learning] Sin tabla entrenada: se usa solo la heurística inicial. "
                  "Ejecuta train_q_learning.py primero.")
 
        self._prev: Dict[int, dict] = {}     # última transición pendiente de cada agente
        self._stuck: Dict[int, int] = {}     # pasos consecutivos sin moverse
        self._episodes = 0                   # episodios vistos (para decaer epsilon)
 
   
    def reset(self, n_agents: int, scenario_id: str) -> None:
        #Se llama al inicio de cada episodio. La tabla Q NO se reinicia el aprendizaje se acumula entre episodios.
        self.task_allocator.reset()
        self._prev.clear()
        self._stuck.clear()
        # Decaimiento de epsilon
        if self.training and self._episodes > 0:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self._episodes += 1
 
    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        #Guarda la tabla Q en disco 
        path = Path(path) if path is not None else self.q_table_path
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q)
        return path
 
   
    def _observe(self, ag, target, snapshot, others) -> Tuple[int, np.ndarray]:
        #Devuelve (índice de estado,acciones)
        pos = (ag.x, ag.y)
        carrying = ag.carrying_shelf_id is not None
 
        # Vectores de hacia dónde mira el agente y hacia dónde queda su izquierda.
        hv = _heading_vector(ag.direction)
        lv = _heading_vector(turn_left(ag.direction))
 
        # Posición del objetivo relativa al agente
        dx, dy = target[0] - ag.x, target[1] - ag.y

        f = dx * hv[0] + dy * hv[1]       # componente hacia adelante
        l = dx * lv[0] + dy * lv[1]       # componente hacia la izquierda
 
        def cell_free(direction):
            # Ve si la celda esta libre
            nx, ny = forward_pos(ag.x, ag.y, direction, snapshot.width, snapshot.height)
            ok = (nx, ny) != pos and is_cell_walkable(nx, ny, carrying, snapshot, pos)
            return ok, (nx, ny)
 
        front_free, front_cell = cell_free(ag.direction)
        left_free, _ = cell_free(turn_left(ag.direction))
        right_free, _ = cell_free(turn_right(ag.direction))
        # Ve si hay un agente en la celda siguiente
        front_agent = front_cell != pos and front_cell in others
 
        state = encode_state(f, l, front_free, left_free, right_free, front_agent, carrying)
        legal = np.array([front_free and not front_agent, True, True, True], dtype=bool)
        return state, legal
 
    def _finish_transition(self, aid, ag, target, nxt) -> None:
    
        # Recuperar lo que el agente hizo en el paso anterior.
        prev = self._prev.pop(aid, None)
        if prev is None:
            return
        pos = (ag.x, ag.y)
        moved = pos != prev["pos"]
        # Contador de pasos sin moverse 
        self._stuck[aid] = 0 if moved else self._stuck.get(aid, 0) + 1
        if not self.training:
            return                          
 
        # Recompensa
        r = STEP_COST
        if prev["action"] == A_NOOP:
            r += WAIT_PENALTY
        if prev["action"] == A_FWD and not moved:
            r += BLOCK_PENALTY               # quiso avanzar pero no pudo
        # El progreso solo se premia si el objetivo no cambió entre pasos
        if target is not None and target == prev["target"]:
            r += PROGRESS_REWARD * (prev["dist"] - manhattan_distance(pos, target))
            if pos == target:
                r += ARRIVAL_BONUS
 
        # Objetivo TD: y = r + gamma * max_a' Q(s', a') 
        if nxt is None:
            y = r                            # fin de la tarea
        else:
            s2, legal2 = nxt
            y = r + self.gamma * float(np.max(np.where(legal2, self.q[s2], -np.inf)))
 
        # Actualización Q
        s, a = prev["state"], prev["action"]
        self.q[s, a] += self.alpha * (y - self.q[s, a])
 
    def _choose(self, aid, state, legal) -> int:
        #Elige una acción  con política epsilon-greedy
        eps = self.epsilon if self.training else 0.0
        if self._stuck.get(aid, 0) >= STUCK_LIMIT:
            eps = max(eps, 0.5)
        legal_idx = np.flatnonzero(legal)
        # Exploración: acción aleatoria entre las posibles
        if self.rng.random() < eps:
            return int(self.rng.choice(legal_idx))
        # Explotación: la de mayor Q entre las posibles
        q = np.where(legal, self.q[state], -np.inf)
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))                 
 
    def select_actions(self, snapshot: WarehouseSnapshot) -> List[int]:
        order = list(range(snapshot.n_agents))
        # El allocator decide, para cada agente, a dónde ir y si debe cargar/soltar.
        tasks = self.task_allocator.update_tasks(snapshot, agent_order=order)
        positions = {a.agent_id: (a.x, a.y) for a in snapshot.agents}
        actions: List[int] = [ACTION_NOOP] * snapshot.n_agents
 
        for aid in order:
            ag = snapshot.agents[aid]
            task = tasks[aid]
            target = task.target_pos
 
            # Caso 1: toca cargar o soltar. Lo ordena el allocator, no se aprende.
            if task.requires_toggle_now(ag):
                self._finish_transition(aid, ag, target, None)
                self._stuck[aid] = 0
                actions[aid] = ACTION_TOGGLE_LOAD
                continue
 
            # Caso 2: sin objetivo, o ya está en él: no hay nada que navegar.
            if target is None or (ag.x, ag.y) == target:
                self._finish_transition(aid, ag, target, None)
                self._stuck[aid] = 0
                actions[aid] = ACTION_NOOP
                continue
 
            # Caso 3: hay que navegar hacia el objetivo (Q-learning).
            others = {p for i, p in positions.items() if i != aid}
            state, legal = self._observe(ag, target, snapshot, others)
            # Primero se aprende de la transición anterior 
            self._finish_transition(aid, ag, target, (state, legal))
 
            # Se decide la nueva acción.
            a_idx = self._choose(aid, state, legal)
            actions[aid] = ACTIONS[a_idx]
            # Se guarda lo necesario para calcular la recompensa en el próximo paso.
            self._prev[aid] = {
                "state": state,
                "action": a_idx,
                "pos": (ag.x, ag.y),
                "target": target,
                "dist": manhattan_distance((ag.x, ag.y), target),
            }
 
        return actions
 