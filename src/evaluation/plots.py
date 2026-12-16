from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from src.env.rware_wrapper import (
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    WarehouseSnapshot,
)
from src.evaluation.metrics import AggregatedSummary

CONTROLLER_COLORS: Dict[str, str] = {
    "greedy_astar": "#8c8c8c",
    "coop_astar": "#2b6cb0",
    "utility_astar": "#2f855a",
    "q_learning": "#d97706",
}

ROBOT_PALETTE: List[Tuple[int, int, int]] = [
    (37, 99, 235),
    (220, 38, 38),
    (5, 150, 105),
    (147, 51, 234),
    (217, 119, 6),
    (8, 145, 178),
    (190, 24, 93),
    (79, 70, 229),
]

MetricSpec = Tuple[str, str, Callable[[AggregatedSummary], Tuple[float, float]]]


def _prepare_bar_data(
    summaries: List[AggregatedSummary],
) -> Tuple[List[str], List[Tuple[str, str]], Dict[Tuple[str, str], AggregatedSummary]]:
    scenarios: List[str] = []
    controllers: List[Tuple[str, str]] = []
    lookup: Dict[Tuple[str, str], AggregatedSummary] = {}

    for s in summaries:
        if s.scenario_id not in scenarios:
            scenarios.append(s.scenario_id)
        c_pair = (s.controller_id, s.controller_name)
        if c_pair not in controllers:
            controllers.append(c_pair)
        lookup[(s.scenario_id, s.controller_id)] = s

    return scenarios, controllers, lookup


def _draw_metric_subplot(
    ax: plt.Axes,
    scenarios: List[str],
    controllers: List[Tuple[str, str]],
    lookup: Dict[Tuple[str, str], AggregatedSummary],
    title: str,
    ylabel: str,
    extractor: Callable[[AggregatedSummary], Tuple[float, float]],
    fontsize_title: int = 12,
    fontsize_label: int = 10,
    fontsize_value: int = 8,
) -> None:
    x = np.arange(len(scenarios))
    n_ctrl = max(1, len(controllers))
    width = min(0.35, 0.8 / n_ctrl)
    max_top = 1.0

    for idx, (cid, cname) in enumerate(controllers):
        offset = (idx - (n_ctrl - 1) / 2.0) * width
        means: List[float] = []
        stds: List[float] = []
        for sc in scenarios:
            item = lookup.get((sc, cid))
            if item is not None:
                m, sd = extractor(item)
            else:
                m, sd = 0.0, 0.0
            means.append(m)
            stds.append(sd)
            max_top = max(max_top, m + sd)

        color = CONTROLLER_COLORS.get(cid, "#4a5568")
        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds if any(v > 0 for v in stds) else None,
            capsize=3,
            label=cname,
            color=color,
            alpha=0.92,
            edgecolor="#1a202c",
            linewidth=0.6,
        )
        for bar, val, sd in zip(bars, means, stds):
            if val >= 100:
                label_txt = f"{val:.0f}"
            elif val >= 10:
                label_txt = f"{val:.1f}"
            else:
                label_txt = f"{val:.2f}" if val < 1.0 and val > 0 else f"{val:.1f}"
            top_y = val + (sd if sd > 0 else 0.0)
            ax.annotate(
                label_txt,
                xy=(bar.get_x() + bar.get_width() / 2.0, top_y),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize_value,
                fontweight="bold",
            )

    ax.set_ylim(0, max_top * 1.18)
    ax.set_title(title, fontsize=fontsize_title, fontweight="bold", pad=8)
    ax.set_ylabel(ylabel, fontsize=fontsize_label)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=12, fontsize=fontsize_label)
    ax.tick_params(axis="y", labelsize=fontsize_label)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def plot_comparative_bars(
    summaries: List[AggregatedSummary],
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """Genera panel 2x2 comparando las 3 metricas oficiales + tiempo de decision."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scenarios, controllers, lookup = _prepare_bar_data(summaries)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    fig.suptitle(
        "Comparación de Estrategias Multi-Agente en RWARE",
        fontsize=15,
        fontweight="bold",
    )

    metrics_cfg: List[Tuple[plt.Axes, str, str, Callable[[AggregatedSummary], Tuple[float, float]]]] = [
        (
            axes[0, 0],
            "Total de Entregas por Episodio (Mayor es mejor)",
            "Entregas",
            lambda s: (s.mean_deliveries, s.std_deliveries),
        ),
        (
            axes[0, 1],
            "Tiempo Promedio por Entrega (Menor es mejor)",
            "Pasos / entrega",
            lambda s: (s.mean_delivery_steps, s.std_delivery_steps),
        ),
        (
            axes[1, 0],
            "Detenciones y Bloqueos Totales (Menor es mejor)",
            "Pasos detenido / bloqueado",
            lambda s: (s.mean_stops, s.std_stops),
        ),
        (
            axes[1, 1],
            "Tiempo Promedio de Decisión (Menor es más rápido)",
            "Milisegundos / paso",
            lambda s: (s.mean_decision_ms, 0.0),
        ),
    ]

    for ax, title, ylabel, extractor in metrics_cfg:
        _draw_metric_subplot(
            ax=ax,
            scenarios=scenarios,
            controllers=controllers,
            lookup=lookup,
            title=title,
            ylabel=ylabel,
            extractor=extractor,
            fontsize_title=11,
            fontsize_label=10,
            fontsize_value=8,
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=min(4, len(controllers)),
        frameon=True,
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_comparative_split(
    summaries: List[AggregatedSummary],
    output_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    """
    Genera dos paneles 1x2 en alta resolucion pensados para diapositivas:
    1) comparacion_productividad.png (Entregas + Pasos por entrega)
    2) comparacion_congestion_costo.png (Detenciones/Bloqueos + Tiempo de decision)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios, controllers, lookup = _prepare_bar_data(summaries)

    panels: List[Tuple[str, str, List[MetricSpec]]] = [
        (
            "comparacion_productividad.png",
            "Productividad y Eficiencia de Entrega en RWARE",
            [
                (
                    "Total de Entregas por Episodio (Mayor es mejor)",
                    "Entregas",
                    lambda s: (s.mean_deliveries, s.std_deliveries),
                ),
                (
                    "Tiempo Promedio por Entrega (Menor es mejor)",
                    "Pasos / entrega",
                    lambda s: (s.mean_delivery_steps, s.std_delivery_steps),
                ),
            ],
        ),
        (
            "comparacion_congestion_costo.png",
            "Congestión, Bloqueos y Costo Computacional en RWARE",
            [
                (
                    "Detenciones y Bloqueos Totales (Menor es mejor)",
                    "Pasos detenido / bloqueado",
                    lambda s: (s.mean_stops, s.std_stops),
                ),
                (
                    "Tiempo Promedio de Decisión (Menor es más rápido)",
                    "Milisegundos / paso",
                    lambda s: (s.mean_decision_ms, 0.0),
                ),
            ],
        ),
    ]

    generated: List[Path] = []
    for filename, suptitle, specs in panels:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
        fig.suptitle(suptitle, fontsize=15, fontweight="bold")

        for ax, (title, ylabel, extractor) in zip(axes, specs):
            _draw_metric_subplot(
                ax=ax,
                scenarios=scenarios,
                controllers=controllers,
                lookup=lookup,
                title=title,
                ylabel=ylabel,
                extractor=extractor,
                fontsize_title=12,
                fontsize_label=10,
                fontsize_value=9,
            )

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.915),
            ncol=min(4, len(controllers)),
            frameon=True,
            fontsize=10,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.85])
        out_path = output_dir / filename
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        generated.append(out_path)

    return generated


def plot_congestion_heatmaps(
    summaries: List[AggregatedSummary],
    reference_snapshots: Dict[str, WarehouseSnapshot],
    output_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    """Genera un mapa de calor 2D de detenciones/bloqueos por escenario."""
    output_dir.mkdir(parents=True, exist_ok=True)
    by_scenario: Dict[str, List[AggregatedSummary]] = {}
    for s in summaries:
        by_scenario.setdefault(s.scenario_id, []).append(s)

    generated: List[Path] = []
    for scenario_id, items in by_scenario.items():
        snap = reference_snapshots.get(scenario_id)
        n_panels = len(items)
        fig, axes = plt.subplots(
            1, n_panels, figsize=(4.8 * n_panels, 4.6), squeeze=False
        )
        vmax = max(float(np.max(it.mean_stop_heatmap)) for it in items)
        vmax = max(1.0, vmax)

        for idx, item in enumerate(items):
            ax = axes[0, idx]
            im = ax.imshow(
                item.mean_stop_heatmap,
                cmap="YlOrRd",
                vmin=0.0,
                vmax=vmax,
                interpolation="nearest",
            )
            if snap is not None:
                # Dibujar casillas de almacenamiento (no-highway) y goals G
                for y in range(snap.height):
                    for x in range(snap.width):
                        if snap.highways[y, x] == 0:
                            rect = plt.Rectangle(
                                (x - 0.46, y - 0.46),
                                0.92,
                                0.92,
                                fill=False,
                                edgecolor="#2d3748",
                                linewidth=0.8,
                                linestyle=":",
                            )
                            ax.add_patch(rect)
                for gx, gy in snap.goals:
                    rect = plt.Rectangle(
                        (gx - 0.48, gy - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#16a34a",
                        linewidth=2.2,
                    )
                    ax.add_patch(rect)
                    ax.text(
                        gx,
                        gy,
                        "G",
                        ha="center",
                        va="center",
                        color="#15803d",
                        fontweight="bold",
                        fontsize=9,
                    )

            ax.set_title(
                f"{item.controller_name}\nDetenciones prom: {item.mean_stops:.1f}",
                fontsize=10,
                fontweight="bold",
            )
            ax.set_xlabel("Columna (x)")
            if idx == 0:
                ax.set_ylabel("Fila (y)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(
            f"Mapa de Calor de Detenciones y Cuellos de Botella: {scenario_id}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        out_file = output_dir / f"heatmap_{scenario_id}.png"
        fig.savefig(out_file, dpi=dpi)
        plt.close(fig)
        generated.append(out_file)

    return generated


def render_snapshot_frame(
    snapshot: WarehouseSnapshot,
    title_header: str,
    deliveries_so_far: int,
    stops_so_far: int,
    cell_px: int = 44,
) -> Image.Image:
    """Renderiza un cuadro RGB nitido del estado de la bodega usando Pillow (sin OpenGL)."""
    hud_h = 48
    img_w = snapshot.width * cell_px
    img_h = hud_h + snapshot.height * cell_px

    img = Image.new("RGB", (img_w, img_h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Barra superior informativa
    draw.rectangle([0, 0, img_w, hud_h], fill=(30, 41, 59))
    hud_line_1 = f"{title_header}"
    hud_line_2 = (
        f"Paso: {snapshot.step_idx} | Entregas: {deliveries_so_far} | "
        f"Detenciones/Bloqueos: {stops_so_far}"
    )
    draw.text((10, 6), hud_line_1, fill=(241, 245, 249))
    draw.text((10, 25), hud_line_2, fill=(148, 163, 184))

    goals_set = set(snapshot.goals)
    req_shelf_positions = {
        (s.x, s.y) for s in snapshot.requested_shelves if not s.is_carried
    }

    # Dibujar celdas base y estanterias estacionadas
    for y in range(snapshot.height):
        for x in range(snapshot.width):
            x0 = x * cell_px
            y0 = hud_h + y * cell_px
            x1 = x0 + cell_px
            y1 = y0 + cell_px

            if (x, y) in goals_set:
                bg = (209, 250, 229)
            elif snapshot.highways[y, x] == 1:
                bg = (241, 245, 249)
            else:
                bg = (226, 232, 240)

            draw.rectangle([x0, y0, x1, y1], fill=bg, outline=(203, 213, 225))

            if (x, y) in goals_set:
                draw.rectangle(
                    [x0 + 2, y0 + 2, x1 - 2, y1 - 2],
                    outline=(22, 163, 74),
                    width=2,
                )
                draw.text(
                    (x0 + cell_px // 2 - 4, y0 + cell_px // 2 - 6),
                    "G",
                    fill=(21, 128, 61),
                )

            if snapshot.shelves_grid[y, x] > 0:
                pad = 5
                if (x, y) in req_shelf_positions:
                    s_fill = (245, 158, 11)
                    s_out = (180, 83, 9)
                else:
                    s_fill = (100, 116, 139)
                    s_out = (51, 65, 85)
                draw.rectangle(
                    [x0 + pad, y0 + pad, x1 - pad, y1 - pad],
                    fill=s_fill,
                    outline=s_out,
                    width=2,
                )

    # Dibujar robots y su orientacion / estado de carga
    for ag in snapshot.agents:
        x0 = ag.x * cell_px
        y0 = hud_h + ag.y * cell_px
        cx = x0 + cell_px // 2
        cy = y0 + cell_px // 2
        color = ROBOT_PALETTE[ag.agent_id % len(ROBOT_PALETTE)]

        # Si el robot lleva una estanteria cargada, dibujar marco exterior de la carga
        if ag.carrying_shelf_id is not None:
            shelf_col = (
                (245, 158, 11) if ag.carrying_requested_shelf else (56, 189, 248)
            )
            draw.rectangle(
                [x0 + 4, y0 + 4, x0 + cell_px - 4, y0 + cell_px - 4],
                outline=shelf_col,
                width=3,
            )

        r = cell_px // 2 - 8
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            fill=color,
            outline=(15, 23, 42),
            width=2,
        )

        # Flecha blanca indicando hacia donde mira el robot
        tip_len = r - 2
        side = 5
        if ag.direction == DIR_UP:
            poly = [(cx, cy - tip_len), (cx - side, cy + 3), (cx + side, cy + 3)]
        elif ag.direction == DIR_DOWN:
            poly = [(cx, cy + tip_len), (cx - side, cy - 3), (cx + side, cy - 3)]
        elif ag.direction == DIR_LEFT:
            poly = [(cx - tip_len, cy), (cx + 3, cy - side), (cx + 3, cy + side)]
        else:  # DIR_RIGHT
            poly = [(cx + tip_len, cy), (cx - 3, cy - side), (cx - 3, cy + side)]
        draw.polygon(poly, fill=(255, 255, 255))

    return img


def save_frames_as_gif(
    frames: List[Image.Image], output_path: Path, fps: int = 8
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No hay cuadros para exportar el GIF.")
    duration_ms = max(40, int(1000 / max(1, fps)))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return output_path