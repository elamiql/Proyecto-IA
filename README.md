# Optimización de una Bodega Automatizada en RWARE

Proyecto de Inteligencia Artificial, Universidad de Concepción  
Integrantes: Luis Martínez Neira, Ignacio Andrés Silva Vera, Agustín Salgado Espinoza

## 1. Descripción del Problema

En una bodega automatizada, múltiples robots deben recoger estanterías solicitadas, llevarlas a estaciones de entrega y devolverlas a posiciones libres de almacenamiento. Al compartir pasillos angostos y zonas de entrega reducidas, aparecen tres problemas principales:

- Conflictos de ruta cuando dos o más robots intentan ocupar la misma celda o cruzarse de frente en un mismo pasillo.
- Tiempos de espera acumulados por robots que quedan retenidos cediendo el paso.
- Congestión y cuellos de botella cerca de las estaciones de entrega.

Este proyecto utiliza el entorno `RWARE` (`rware==2.0.0` sobre `Gymnasium`) para evaluar bajo las mismas condiciones tres estrategias de coordinación multi-agente, contrastadas además contra una línea base individual sin coordinación:

- **Referencia sin coordinación (`greedy_astar`):** cada robot calcula su camino con A\* individual ignorando las trayectorias de los demás agentes.
1. **Cooperative A\* con prioridades fijas (`coop_astar`):** planificación espacio-temporal con tabla de reservas y orden estático entre agentes.
2. **Cooperative A\* con prioridades dinámicas basadas en utilidad (`utility_astar`):** asignación y orden de planificación determinados en tiempo real mediante una función de utilidad multi-criterio.
3. **Q-Learning multi-agente (`q_learning`):** aprendizaje por refuerzo tabular con representación de estado local relativa al robot, tabla Q compartida y moldeo de recompensas durante el entrenamiento.

## 2. Funcionamiento del Entorno RWARE

El simulador trabaja sobre una grilla bidimensional con coordenadas `(x, y)` para las entidades (`0 <= x < width`, `0 <= y < height`) y matrices internas indexadas como `[y, x]`.

### Acciones disponibles por robot
En cada paso de simulación, cada robot ejecuta una de cinco acciones discretas:

| ID | Acción | Efecto (consume 1 paso) |
| :---: | :--- | :--- |
| `0` | `NOOP` | Permanece en su posición y orientación actual. |
| `1` | `FORWARD` | Avanza una celda en la dirección hacia la que mira (`UP`, `DOWN`, `LEFT`, `RIGHT`). |
| `2` | `LEFT` | Gira 90° en sentido antihorario en el mismo lugar. |
| `3` | `RIGHT` | Gira 90° en sentido horario en el mismo lugar. |
| `4` | `TOGGLE_LOAD` | Carga una estantería ubicada bajo el robot o descarga la que lleva. |

### Reglas de movimiento y colisión
- **Robot sin carga:** puede desplazarse tanto por pasillos como por debajo de estanterías estacionadas; solo colisiona con los límites del mapa y con otros robots.
- **Robot con carga:** colisiona con otros robots y también con cualquier otra estantería estacionada, por lo que solo puede circular por pasillos o celdas vacías.
- **Conflictos entre robots:** si dos agentes intentan entrar a la misma celda, avanzar hacia un agente detenido o intercambiar posiciones de frente, el entorno cancela el avance y lo convierte en `NOOP`.

### Ciclo de una entrega
1. **Recogida:** el robot va sin carga hasta una estantería incluida en la cola de pedidos activos (`request_queue`) y ejecuta `TOGGLE_LOAD`.
2. **Entrega:** el robot traslada la estantería por los pasillos hasta pisar una celda de meta (`goal`). En `RWARE` la entrega se registra automáticamente al pisar la meta (`reward = +1.0`) y se genera un nuevo pedido en la cola; no se suelta la estantería sobre la meta porque los pasillos no permiten descarga.
3. **Retorno:** tras entregar, el robot sigue cargando esa estantería y debe llevarla a una celda de almacenamiento vacía (fuera de los pasillos) para soltarla con `TOGGLE_LOAD` antes de tomar otro pedido.

## 3. Estrategias Implementadas

Todos los controladores implementan la interfaz común `BaseWarehouseController` (`select_actions(snapshot) -> list[int]`), operando sobre el mismo adaptador del entorno y el mismo gestor base de subtareas.

### 3.0 Referencia A\* Individual sin Coordinación (`src/agents/greedy_astar.py`)
- Cada agente planifica de manera egoísta su ruta más corta en `(x, y, dirección)` sin considerar las posiciones futuras de otros robots.
- Permite cuantificar cuánto colapsa el flujo de la bodega en pasillos compartidos cuando no existe coordinación multi-agente.

### 3.1 Cooperative A\* con Prioridades Fijas (`src/agents/coop_astar.py`)
- Mantiene una tabla de reservas espacio-temporales `(x, y, t)` y de transiciones entre celdas contiguas para impedir colisiones de posición y cruces frontales.
- Planifica en cuatro dimensiones `(x, y, dirección, t)` dentro de una ventana temporal finita considerando avances, giros, esperas (`NOOP`) y maniobras cortas de despeje cuando su celda es requerida por un agente prioritario.
- Resuelve las rutas respetando un orden fijo de prioridad (`0, 1, ..., N-1`).

### 3.2 Agentes Basados en Utilidad con Prioridades Dinámicas (`src/agents/utility_astar.py`)
- Construye en cada paso un mapa de congestión a partir de la concentración de robots en pasillos y accesos a metas.
- Evalúa para cada robot una función de utilidad $U_i(t)$ compuesta por cuatro criterios:
  1. Distancia restante hasta su destino actual.
  2. Tiempo acumulado de espera (para evitar inanición en robots retenidos).
  3. Nivel de congestión en la ruta proyectada.
  4. Impacto de su posición y movimiento sobre el bloqueo de otros robots (por ejemplo, despejar metas o entradas de pasillos únicos).
- Usa esta utilidad tanto para ordenar dinámicamente quién reserva ruta primero como para penalizar pasillos saturados y repartir mejor la elección de pedidos y metas.

### 3.3 Q-Learning Multi-Agente (`src/agents/q_learning.py` y `train_qlearning.py`)
- Recibe la coordenada del objetivo de la etapa activa y controla directamente las cinco acciones primitivas de `RWARE`.
- Discretiza la observación en un estado relativo compacto desde la perspectiva del robot: condición de carga/descarga sobre el objetivo, dirección y tramo de distancia hacia el destino, estado de carga y ocupación de las cuatro celdas vecinas (libre, obstáculo estático u otro robot).
- Utiliza una tabla Q compartida entre los agentes con exploración $\epsilon$-greedy y moldeo de recompensas durante el entrenamiento para superar la recompensa dispersa de `RWARE`. Durante la evaluación final el moldeo se desactiva.

## 4. Escenarios de Prueba, Métricas y Visualizaciones

Los experimentos se ejecutan con las mismas semillas aleatorias y un horizonte de 500 pasos por episodio sobre cuatro configuraciones:

| Escenario | Tipo | Configuración | Objetivo de la prueba |
| :--- | :--- | :--- | :--- |
| `normal_baja` | Normal | `rware-tiny-2ag-v2` (2 robots) | Validar coordinación base con baja interferencia. |
| `normal_media` | Normal | `rware-small-4ag-v2` (4 robots) | Evaluar flujo continuo con tráfico moderado en metas. |
| `borde_saturacion` | Caso borde | `rware-tiny-6ag-v2` (6 robots en mapa chico) | Medir degradación por alta densidad sobre solo 2 metas. |
| `borde_pasillo_estrecho` | Caso borde | Layout personalizado con pasillos de 1 celda y cuello de botella central (4 robots) | Forzar cruces frontales, cesión de paso y desvío de rutas. |

### Métricas registradas y salidas generadas
1. **Número total de entregas (`total_deliveries`):** pedidos completados por episodio (productividad total).
2. **Tiempo promedio de entrega (`avg_delivery_steps`):** pasos promedio requeridos por cada entrega completada.
3. **Cantidad de detenciones y bloqueos (`total_stops`, desglosado en `wait_noop_steps` y `blocked_moves`):** pasos en espera y avances cancelados por congestión.
4. **Tiempo de decisión por paso (`avg_decision_ms`):** costo computacional promedio en milisegundos de cada controlador.
5. **Mapas de calor y animaciones GIF:** el evaluador exporta en `results/plots/` gráficos comparativos de barras, mapas de calor espaciales (`heatmap_<escenario>.png`) mostrando en qué celdas se concentran los bloqueos, y animaciones `.gif` opcionales de los episodios.

## 5. Estructura del Repositorio

```text
Proyecto/
├── README.md
├── requirements.txt
├── main.py                             # Ejecución de experimentos, tablas, heatmaps y GIFs
├── train_qlearning.py                  # Entrenamiento del agente Q-Learning
├── src/
│   ├── env/
│   │   ├── rware_wrapper.py            # Adaptador sobre Gymnasium/RWARE y estado estructurado
│   │   └── scenarios.py                # Escenarios estándar y layout de pasillos estrechos
│   ├── utils/
│   │   ├── task_allocator.py           # Gestión de etapas (recogida, entrega y retorno)
│   │   └── pathfinding.py              # Funciones geométricas y A* base de un agente
│   ├── agents/
│   │   ├── base_controller.py          # Interfaz común BaseWarehouseController
│   │   ├── greedy_astar.py             # Referencia A* individual sin coordinación
│   │   ├── coop_astar.py               # Cooperative A* con prioridades fijas
│   │   ├── utility_astar.py            # Cooperative A* con prioridades dinámicas por utilidad
│   │   └── q_learning.py               # Controlador Q-Learning multi-agente
│   └── evaluation/
│       ├── metrics.py                  # Registro de métricas y matriz espacial de detenciones
│       ├── runner.py                   # Ejecución multi-semilla y exportación CSV
│       └── plots.py                    # Gráficos comparativos, heatmaps y renderizado GIF
├── models/                             # Tabla Q entrenada (qtable.pkl)
└── results/
    ├── raw/                            # Resultados detallados en CSV
    └── plots/                          # Gráficos PNG, heatmaps y animaciones GIF
```

## 6. Instalación y Uso

Requisitos probados con Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

Entrenar la tabla Q (requerido antes de evaluar el controlador `q_learning`):

```powershell
.\.venv\Scripts\python train_qlearning.py
```

Ejecutar los experimentos comparativos y generar gráficos en `results/`:

```powershell
# Correr todos los controladores disponibles en los 4 escenarios
.\.venv\Scripts\python main.py

# Correr controladores o escenarios específicos
.\.venv\Scripts\python main.py --controllers greedy_astar coop_astar utility_astar --scenarios normal_baja borde_pasillo_estrecho --episodes 5

# Exportar animación GIF de demostración para presentación
.\.venv\Scripts\python main.py --controllers greedy_astar coop_astar --scenarios borde_pasillo_estrecho --episodes 1 --save-gif

# Abrir ventana visual interactiva de RWARE
.\.venv\Scripts\python main.py --controllers coop_astar --scenarios borde_pasillo_estrecho --episodes 1 --render
```

## 7. División de Módulos e Integración del Equipo

La infraestructura compartida (`src/env/`, `src/utils/`, `src/evaluation/`, `src/agents/base_controller.py`, `src/agents/greedy_astar.py` y `main.py`) ya está cerrada y funcional. Para evitar conflictos al integrar, no se deben modificar esos archivos ni crear scripts con nombres distintos fuera de la estructura definida: `main.py` detecta e incluye automáticamente cada controlador en las tablas y gráficos apenas su archivo deja de estar vacío y define la clase esperada.

### Módulo 1: Cooperative A\* con Prioridades Fijas (integrado en `main`)
- **Archivo:** `src/agents/coop_astar.py`
- **Clase:** `CoopAStarController(BaseWarehouseController)` (`controller_id = "coop_astar"`).
- Expone también `ReservationTable`, `spacetime_astar`, `find_evasion_target` y `pre_reserve_unmovable_next_step` para ser reutilizados por el módulo de utilidad.

### Módulo 2: Agentes Basados en Utilidad con Prioridades Dinámicas
- **Rama sugerida:** `parte-utilidad`
- **Único archivo a implementar:** `src/agents/utility_astar.py` (creado vacío en el repositorio).
- **Contrato obligatorio:** definir `UtilityAStarController(BaseWarehouseController)` con `controller_id = "utility_astar"` e implementar `reset(self, n_agents: int, scenario_id: str) -> None` y `select_actions(self, snapshot: WarehouseSnapshot) -> List[int]`.
- **Qué debe incluir:** mapa dinámico de congestión, función de utilidad con los 4 criterios (distancia restante, espera acumulada, congestión en ruta e impacto sobre otros robots), ordenamiento dinámico de prioridades sobre `ReservationTable`, funciones de puntaje (`shelf_scorer`, `goal_scorer`, `return_scorer`) para `TaskAllocator.update_tasks(...)` y maniobra de cesión de paso en pasillos estrechos.
- **Validación local antes de subir:**
  ```powershell
  .\.venv\Scripts\python main.py --controllers coop_astar utility_astar --episodes 3
  ```

### Módulo 3: Q-Learning Multi-Agente
- **Rama sugerida:** `parte-qlearning`
- **Únicos archivos a implementar:** `src/agents/q_learning.py` y `train_qlearning.py` (creados vacíos en el repositorio), guardando el modelo entrenado en `models/qtable.pkl`.
- **Contrato obligatorio:** definir en `src/agents/q_learning.py` la clase `QLearningController(BaseWarehouseController)` con `controller_id = "q_learning"`, cargando automáticamente `models/qtable.pkl` si existe, e implementar `reset(self, n_agents: int, scenario_id: str) -> None` y `select_actions(self, snapshot: WarehouseSnapshot) -> List[int]`.
- **Qué debe incluir:** codificación compacta de estado relativo al robot (`encode_state`), tabla Q compartida entre agentes con política epsilon-greedy, moldeo de recompensas durante el entrenamiento (`train_qlearning.py`), exportación de curva de entrenamiento y persistencia en `models/qtable.pkl`.
- **Validación local antes de subir:**
  ```powershell
  .\.venv\Scripts\python train_qlearning.py
  .\.venv\Scripts\python main.py --controllers coop_astar q_learning --episodes 3
  ```

## 8. Referencias

- Christianos, F., Schäfer, L., & Albrecht, S. V. (2020). *Shared Experience Actor-Critic for Multi-Agent Reinforcement Learning*. Advances in Neural Information Processing Systems (NeurIPS). https://github.com/uoe-agents/robotic-warehouse
- Silver, D. (2005). *Cooperative Pathfinding*. Proceedings of the AAAI Conference on Artificial Intelligence and Interactive Digital Entertainment (AIIDE), 117-122. https://doi.org/10.1609/aiide.v1i1.18726
- Okumura, K., Machida, M., Défago, X., & Tamura, Y. (2019). *Priority Inheritance with Backtracking for Iterative Multi-agent Path Finding*. Proceedings of IJCAI. https://www.ijcai.org/Proceedings/2019/76
- Li, J., Tinka, A., Kiesel, S., Durham, J. W., Kumar, T. K. S., & Koenig, S. (2021). *Lifelong Multi-Agent Path Finding in Large-Scale Warehouses*. Proceedings of AAAI. https://ojs.aaai.org/index.php/AAAI/article/view/17344
- Ng, A. Y., Harada, D., & Russell, S. (1999). *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*. Proceedings of ICML.
