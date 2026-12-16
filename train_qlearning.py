from __future__ import annotations
 
import argparse
from pathlib import Path
 
import numpy as np
 
from src.agents.q_learning import DEFAULT_Q_TABLE_PATH, QLearningController
from src.env.rware_wrapper import RwareAdapter
from src.env.scenarios import DEFAULT_SCENARIO_ORDER
 
 
def run_training_episode(controller, scenario_id, seed, max_steps):
    env = RwareAdapter(scenario_id=scenario_id, max_steps=max_steps, render_mode=None)
    try:
        snapshot = env.reset(seed=seed)
        controller.reset(n_agents=snapshot.n_agents, scenario_id=scenario_id)
        deliveries, steps, done = 0.0, 0, False
        while not done:
            actions = controller.select_actions(snapshot)
            snapshot, _, terminated, truncated, info = env.step(actions)
            deliveries += info["deliveries_this_step"]   # mismo conteo que usa RwareAdapter
            steps += 1
            done = terminated or truncated
        return deliveries, steps
    finally:
        env.close()
 
 
def main():
    p = argparse.ArgumentParser(description="Entrenamiento de Q-learning para RWARE.")
    p.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIO_ORDER,
                   help="IDs de escenario (por defecto, los cuatro del benchmark; "
                        "se rotan episodio a episodio)")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed-base", type=int, default=10_000)
    p.add_argument("--out", default=str(DEFAULT_Q_TABLE_PATH))
    p.add_argument("--fresh", action="store_true",
                   help="Ignora una tabla existente y empieza de la heurística inicial")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--epsilon", type=float, default=0.30)
    p.add_argument("--epsilon-min", type=float, default=0.02)
    p.add_argument("--epsilon-decay", type=float, default=0.995)
    p.add_argument("--save-every", type=int, default=25)
    a = p.parse_args()
 
    controller = QLearningController(
        q_table_path=a.out, training=True, load_table=not a.fresh,
        alpha=a.alpha, gamma=a.gamma, epsilon=a.epsilon,
        epsilon_min=a.epsilon_min, epsilon_decay=a.epsilon_decay,
    )
    print(f"Entrenando {a.episodes} episodios sobre {a.scenarios} "
          f"(tabla {'reanudada' if controller.table_loaded else 'nueva'})")
 
    recent = []
    for ep in range(a.episodes):
        scenario = a.scenarios[ep % len(a.scenarios)]
        seed = a.seed_base + ep
        deliveries, steps = run_training_episode(controller, scenario, seed, a.max_steps)
        recent.append(deliveries)
 
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"ep {ep + 1:4d}/{a.episodes} | {scenario} | entregas={deliveries:.0f} "
                  f"| media(10)={np.mean(recent[-10:]):.2f} | eps={controller.epsilon:.3f}")
        if (ep + 1) % a.save_every == 0:
            controller.save()
 
    path = controller.save()
    visited = int(np.count_nonzero(np.any(controller.q != 0, axis=1)))
    print(f"\nTabla guardada en: {Path(path).resolve()}")
    print(f"Estados con valores distintos de 0: {visited}")
 
 
if __name__ == "__main__":
    main()
 