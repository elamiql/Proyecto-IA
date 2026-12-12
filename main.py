import argparse
from pathlib import Path

from src.env.scenarios import DEFAULT_SCENARIO_ORDER, SCENARIOS
from src.evaluation.plots import plot_comparative_bars, plot_congestion_heatmaps
from src.evaluation.runner import print_summary_table, run_benchmark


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
        "--no-plots",
        action="store_true",
        help="Omitir generacion de graficos PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path("results")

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
            summaries, results_dir / "plots" / "comparacion_metricas.png"
        )
        heatmaps = plot_congestion_heatmaps(
            summaries, ref_snapshots, results_dir / "plots"
        )
        print(f"Grafico comparativo guardado en: {bars_path}")
        print(f"Mapas de calor generados ({len(heatmaps)}): {[str(p) for p in heatmaps]}")

    if args.save_gif:
        print(f"Animaciones GIF guardadas en: {results_dir / 'plots'}")


if __name__ == "__main__":
    main()
