import argparse
import csv
from pathlib import Path
from typing import List

import numpy as np

from src.env.scenarios import DEFAULT_SCENARIO_ORDER, SCENARIOS
from src.evaluation.metrics import AggregatedSummary
from src.evaluation.plots import (
    plot_comparative_bars,
    plot_comparative_split,
    plot_congestion_heatmaps,
)
from src.evaluation.runner import print_summary_table, run_benchmark


def load_summaries_from_csv(summary_csv: Path) -> List[AggregatedSummary]:
    """Carga AggregatedSummary desde results/raw/summary_metrics.csv para regenerar graficos."""
    if not summary_csv.exists():
        raise FileNotFoundError(
            f"No existe {summary_csv}. Ejecuta primero main.py sin --from-csv."
        )
    summaries: List[AggregatedSummary] = []
    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            summaries.append(
                AggregatedSummary(
                    scenario_id=row["scenario_id"],
                    controller_id=row["controller_id"],
                    controller_name=row["controller_name"],
                    episodes=int(row["episodes"]),
                    mean_deliveries=float(row["mean_deliveries"]),
                    std_deliveries=float(row["std_deliveries"]),
                    mean_delivery_steps=float(row["mean_delivery_steps"]),
                    std_delivery_steps=float(row["std_delivery_steps"]),
                    mean_stops=float(row["mean_stops"]),
                    std_stops=float(row["std_stops"]),
                    mean_wait_noops=float(row["mean_wait_noops"]),
                    mean_blocked_moves=float(row["mean_blocked_moves"]),
                    mean_decision_ms=float(row["mean_decision_ms"]),
                    mean_stop_heatmap=np.zeros((1, 1), dtype=np.float32),
                )
            )
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluacion de estrategias multi-agente sobre RWARE"
    )
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=None,
        help="IDs de controladores a evaluar (ej: greedy_astar coop_astar utility_astar q_learning).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=DEFAULT_SCENARIO_ORDER,
        choices=list(SCENARIOS.keys()),
        help="Escenarios a ejecutar.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Cantidad de episodios (semillas fijas) por escenario.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Pasos maximos por episodio (por defecto usa 500).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Abrir ventana visual en vivo de RWARE.",
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Guardar animacion GIF del primer episodio en results/plots/.",
    )
    parser.add_argument(
        "--gif-frames",
        type=int,
        default=180,
        help="Cantidad maxima de cuadros a grabar cuando se activa --save-gif.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolucion (DPI) de los graficos PNG generados (por defecto 300).",
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Regenera los graficos comparativos desde results/raw/summary_metrics.csv sin re-simular.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Omitir generacion de graficos PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path("results")

    if args.from_csv:
        summaries = load_summaries_from_csv(results_dir / "raw" / "summary_metrics.csv")
        print_summary_table(summaries)
        if not args.no_plots and summaries:
            bars_path = plot_comparative_bars(
                summaries,
                results_dir / "plots" / "comparacion_metricas.png",
                dpi=args.dpi,
            )
            split_paths = plot_comparative_split(
                summaries,
                results_dir / "plots",
                dpi=args.dpi,
            )
            print(f"Grafico comparativo 2x2 guardado en: {bars_path}")
            print(
                f"Graficos separados para diapositivas ({len(split_paths)}): "
                f"{[str(p) for p in split_paths]}"
            )
        return

    _, summaries, ref_snapshots = run_benchmark(
        scenario_ids=args.scenarios,
        controller_ids=args.controllers,
        episodes=args.episodes,
        max_steps=args.max_steps,
        render_live=args.render,
        save_gif=args.save_gif,
        gif_frames=args.gif_frames,
        results_dir=results_dir,
    )

    print_summary_table(summaries)
    print(f"\nCSVs guardados en: {results_dir / 'raw'}")

    if not args.no_plots and summaries:
        bars_path = plot_comparative_bars(
            summaries,
            results_dir / "plots" / "comparacion_metricas.png",
            dpi=args.dpi,
        )
        split_paths = plot_comparative_split(
            summaries,
            results_dir / "plots",
            dpi=args.dpi,
        )
        heatmaps = plot_congestion_heatmaps(
            summaries,
            ref_snapshots,
            results_dir / "plots",
            dpi=args.dpi,
        )
        print(f"Grafico comparativo 2x2 guardado en: {bars_path}")
        print(
            f"Graficos separados para diapositivas ({len(split_paths)}): "
            f"{[str(p) for p in split_paths]}"
        )
        print(f"Mapas de calor generados ({len(heatmaps)}): {[str(p) for p in heatmaps]}")

    if args.save_gif:
        print(f"Animaciones GIF guardadas en: {results_dir / 'plots'}")


if __name__ == "__main__":
    main()