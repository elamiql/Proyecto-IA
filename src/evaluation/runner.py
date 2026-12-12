import csv
import importlib
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image

from src.agents.base_controller import BaseWarehouseController
from src.env.rware_wrapper import RwareAdapter, WarehouseSnapshot
from src.evaluation.metrics import (
    AggregatedSummary,
    EpisodeMetricsTracker,
    EpisodeResult,
    aggregate_results,
)
from src.evaluation.plots import render_snapshot_frame, save_frames_as_gif

# Registro oficial de modulos y clases esperadas en el proyecto
CONTROLLER_SPECS: List[Tuple[str, str, str]] = [
    ("greedy_astar", "src.agents.greedy_astar", "GreedyAStarController"),
    ("coop_astar", "src.agents.coop_astar", "CoopAStarController"),
    ("utility_astar", "src.agents.utility_astar", "UtilityAStarController"),
    ("q_learning", "src.agents.q_learning", "QLearningController"),
]

DEFAULT_SEEDS: List[int] = [42, 101, 202, 303, 404]


def discover_controllers(
    requested_ids: Optional[List[str]] = None,
) -> Dict[str, Callable[[], BaseWarehouseController]]:
    """
    Descubre dinamicamente los controladores implementados.
    Si un archivo de otra parte sigue vacio (0 bytes o sin la clase definida),
    informa por consola y lo omite limpiamente sin lanzar error.
    """
    factories: Dict[str, Callable[[], BaseWarehouseController]] = {}
    req_set = set(requested_ids) if requested_ids else None

    for cid, mod_path, cls_name in CONTROLLER_SPECS:
        if req_set is not None and cid not in req_set:
            continue

        try:
            module = importlib.import_module(mod_path)
        except Exception as exc:
            print(f"[Aviso] No se pudo importar {mod_path}: {exc}")
            continue

        cls_obj = getattr(module, cls_name, None)
        if cls_obj is None:
            print(
                f"[Info] Controlador '{cid}' ({mod_path}.{cls_name}) aun vacio/pendiente; omitiendo."
            )
            continue

        factories[cid] = cls_obj

    return factories


def run_single_episode(
    scenario_id: str,
    controller: BaseWarehouseController,
    seed: int,
    max_steps: Optional[int] = None,
    render_live: bool = False,
    record_gif_path: Optional[Path] = None,
    gif_max_frames: int = 180,
) -> Tuple[EpisodeResult, WarehouseSnapshot]:
    render_mode = "human" if render_live else None
    env = RwareAdapter(
        scenario_id=scenario_id,
        max_steps=max_steps,
        render_mode=render_mode,
    )
    try:
        snapshot = env.reset(seed=seed)
        initial_snapshot = snapshot
        controller.reset(n_agents=snapshot.n_agents, scenario_id=scenario_id)

        tracker = EpisodeMetricsTracker(
            scenario_id=scenario_id,
            controller_id=controller.controller_id,
            controller_name=controller.display_name,
            seed=seed,
            initial_snapshot=snapshot,
        )

        frames: List[Image.Image] = []
        if record_gif_path is not None:
            frames.append(
                render_snapshot_frame(
                    snapshot=snapshot,
                    title_header=f"{scenario_id} | {controller.display_name}",
                    deliveries_so_far=0,
                    stops_so_far=0,
                )
            )

        done = False
        while not done:
            t0 = time.perf_counter()
            actions = controller.select_actions(snapshot)
            decision_ms = (time.perf_counter() - t0) * 1000.0

            next_snapshot, rewards, terminated, truncated, info = env.step(actions)
            tracker.record_step(
                prev_snapshot=snapshot,
                actions=actions,
                rewards=rewards,
                info=info,
                decision_ms=decision_ms,
            )

            if render_live:
                env.render()

            if record_gif_path is not None and len(frames) < gif_max_frames:
                frames.append(
                    render_snapshot_frame(
                        snapshot=next_snapshot,
                        title_header=f"{scenario_id} | {controller.display_name}",
                        deliveries_so_far=tracker.total_deliveries,
                        stops_so_far=tracker.wait_noop_steps + tracker.blocked_moves,
                    )
                )

            snapshot = next_snapshot
            done = terminated or truncated

        if record_gif_path is not None and frames:
            save_frames_as_gif(frames, record_gif_path, fps=8)

        return tracker.finalize(), initial_snapshot
    finally:
        env.close()


def run_benchmark(
    scenario_ids: List[str],
    controller_ids: Optional[List[str]] = None,
    episodes: int = 3,
    max_steps: Optional[int] = None,
    render_live: bool = False,
    save_gif: bool = False,
    gif_frames: int = 180,
    results_dir: Path = Path("results"),
) -> Tuple[List[EpisodeResult], List[AggregatedSummary], Dict[str, WarehouseSnapshot]]:
    factories = discover_controllers(controller_ids)
    if not factories:
        raise RuntimeError("No hay controladores disponibles para ejecutar.")

    seeds = [
        DEFAULT_SEEDS[i] if i < len(DEFAULT_SEEDS) else 1000 + i * 37
        for i in range(episodes)
    ]

    all_results: List[EpisodeResult] = []
    reference_snapshots: Dict[str, WarehouseSnapshot] = {}

    for sc_id in scenario_ids:
        print(f"\n=== Escenario: {sc_id} ({episodes} episodios) ===")
        for cid, factory in factories.items():
            controller = factory()
            ctrl_results: List[EpisodeResult] = []
            for ep_idx, seed in enumerate(seeds):
                gif_path: Optional[Path] = None
                if save_gif and ep_idx == 0:
                    gif_path = (
                        results_dir / "plots" / f"demo_{sc_id}_{cid}.gif"
                    )

                res, init_snap = run_single_episode(
                    scenario_id=sc_id,
                    controller=controller,
                    seed=seed,
                    max_steps=max_steps,
                    render_live=render_live,
                    record_gif_path=gif_path,
                    gif_max_frames=gif_frames,
                )
                if sc_id not in reference_snapshots:
                    reference_snapshots[sc_id] = init_snap
                ctrl_results.append(res)
                all_results.append(res)

            mean_deliv = sum(r.total_deliveries for r in ctrl_results) / len(ctrl_results)
            mean_steps = sum(r.avg_delivery_steps for r in ctrl_results) / len(ctrl_results)
            mean_stops = sum(r.total_stops for r in ctrl_results) / len(ctrl_results)
            mean_blocked = sum(r.blocked_moves for r in ctrl_results) / len(ctrl_results)
            mean_ms = sum(r.avg_decision_ms for r in ctrl_results) / len(ctrl_results)
            print(
                f"  [{controller.display_name:<38}] "
                f"Entregas: {mean_deliv:5.2f} | "
                f"Pasos/Entrega: {mean_steps:6.1f} | "
                f"Detenciones: {mean_stops:6.1f} (Bloqueos: {mean_blocked:5.1f}) | "
                f"{mean_ms:5.2f} ms/paso"
            )

    summaries = aggregate_results(all_results)
    export_results_csv(all_results, summaries, results_dir / "raw")
    return all_results, summaries, reference_snapshots


def export_results_csv(
    results: List[EpisodeResult],
    summaries: List[AggregatedSummary],
    raw_dir: Path,
) -> Tuple[Path, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    episodes_csv = raw_dir / "episodes_metrics.csv"
    summary_csv = raw_dir / "summary_metrics.csv"

    with episodes_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario_id",
                "controller_id",
                "controller_name",
                "seed",
                "steps_run",
                "total_deliveries",
                "avg_delivery_steps",
                "total_stops",
                "wait_noop_steps",
                "blocked_moves",
                "avg_decision_ms",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.scenario_id,
                    r.controller_id,
                    r.controller_name,
                    r.seed,
                    r.steps_run,
                    r.total_deliveries,
                    f"{r.avg_delivery_steps:.2f}",
                    r.total_stops,
                    r.wait_noop_steps,
                    r.blocked_moves,
                    f"{r.avg_decision_ms:.4f}",
                ]
            )

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario_id",
                "controller_id",
                "controller_name",
                "episodes",
                "mean_deliveries",
                "std_deliveries",
                "mean_delivery_steps",
                "std_delivery_steps",
                "mean_stops",
                "std_stops",
                "mean_wait_noops",
                "mean_blocked_moves",
                "mean_decision_ms",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.scenario_id,
                    s.controller_id,
                    s.controller_name,
                    s.episodes,
                    f"{s.mean_deliveries:.2f}",
                    f"{s.std_deliveries:.2f}",
                    f"{s.mean_delivery_steps:.2f}",
                    f"{s.std_delivery_steps:.2f}",
                    f"{s.mean_stops:.2f}",
                    f"{s.std_stops:.2f}",
                    f"{s.mean_wait_noops:.2f}",
                    f"{s.mean_blocked_moves:.2f}",
                    f"{s.mean_decision_ms:.4f}",
                ]
            )

    return episodes_csv, summary_csv


def print_summary_table(summaries: List[AggregatedSummary]) -> None:
    print("\n" + "=" * 112)
    print(
        f"{'Escenario':<24} | {'Controlador':<36} | {'Entregas':>10} | "
        f"{'Pasos/Ent':>10} | {'Detenciones':>12} | {'ms/paso':>8}"
    )
    print("-" * 112)
    for s in summaries:
        deliv_str = f"{s.mean_deliveries:.2f}±{s.std_deliveries:.2f}"
        steps_str = f"{s.mean_delivery_steps:.1f}"
        stops_str = f"{s.mean_stops:.1f}"
        ms_str = f"{s.mean_decision_ms:.2f}"
        print(
            f"{s.scenario_id:<24} | {s.controller_name:<36} | {deliv_str:>10} | "
            f"{steps_str:>10} | {stops_str:>12} | {ms_str:>8}"
        )
    print("=" * 112)
