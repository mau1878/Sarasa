"""Gráfico estacional / comparación interanual: el mismo activo, un año por línea.

Cada año se rebasea a 0 en la misma fecha del calendario (p. ej. 1° de enero o 1° de septiembre) y se
dibuja contra los días transcurridos desde esa fecha, de modo que se pueden superponer años distintos.
"""
import argparse
import os
from datetime import date, datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from returns_evolution_plot import (
    fetch_data, get_line_colors, _spread_labels, _avoid_title_overlap, _label_fontsize,
    BG_COLOR, PAPER_COLOR, TEXT_COLOR, GRID_COLOR,
)

CURRENT_COLOR = '#ffee77'
MEAN_COLOR = '#ffffff'
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
MESES_LARGOS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                "septiembre", "octubre", "noviembre", "diciembre"]
NOMBRES_INDICES = {"^GSPC": "S&P 500", "^SPX": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "Nasdaq Composite",
                   "^NDX": "Nasdaq 100", "^RUT": "Russell 2000", "^MERV": "Merval"}


def _periodo(years, extra=(), crosses=False):
    """Texto con los años graficados: '1928–2026', '2022–2026 y 2008' o '2018, 2020, 2022'."""
    fmt = (lambda y: f"{y}/{(y + 1) % 100:02d}") if crosses else str
    base = sorted(y for y in years if y not in extra)
    if len(base) > 2 and base[-1] - base[0] == len(base) - 1:
        txt = f"{fmt(base[0])}–{fmt(base[-1])}"
    elif len(base) <= 8:
        txt = ", ".join(fmt(y) for y in base)
    else:
        txt = f"{len(base)} años entre {fmt(base[0])} y {fmt(base[-1])}"
    return txt + "".join(f" y {fmt(y)}" for y in extra)


def _parse_md(s, default):
    """'MM-DD' o 'DD/MM' -> (mes, día)."""
    if not s:
        return default
    s = s.strip()
    if "/" in s:
        d, m = s.split("/")[:2]
        return int(m), int(d)
    m, d = s.split("-")[-2:]
    return int(m), int(d)


def _safe_date(y, m, d):
    """Evita el 29/02 en años no bisiestos."""
    try:
        return date(y, m, d)
    except ValueError:
        return date(y, m, d - 1)


def seasonal_windows(series, start_md, end_md, years):
    """Devuelve {año: (x_días, retorno %)} para cada año con datos suficientes en la ventana."""
    sm, sd = start_md
    em, ed = end_md
    crosses = (em, ed) < (sm, sd)          # la ventana cruza fin de año (p. ej. 01-sep a 31-mar)
    out = {}
    for y in years:
        d0 = pd.Timestamp(_safe_date(y, sm, sd))
        d1 = pd.Timestamp(_safe_date(y + (1 if crosses else 0), em, ed))
        s = series.loc[:d1].dropna()
        # Base = último cierre ANTERIOR a la fecha de inicio (p. ej. el cierre del 31/12 para un 1/1), de modo
        # que el primer día de la ventana ya cuenta en el retorno.
        before = s.loc[:d0 - pd.Timedelta(days=1)]
        if before.empty or (d0 - before.index[-1]).days > 7:
            continue                                   # el activo todavía no cotizaba en esa fecha
        w = s.loc[before.index[-1]:]
        if len(w) < 2:
            continue
        x = np.maximum((w.index - d0).days.values.astype(float), 0.0)   # la base se dibuja en x = 0
        out[y] = (x, ((w / w.iloc[0]) - 1).values * 100)
    return out


def plot_seasonal(series, name, start_md, end_md, windows, show_mean=True, output_path="seasonal_plot.png",
                  highlight=None, mean_exclude=(), ghost=False, n_outliers=0,
                  ghost_alpha=0.22, ghost_halo=False):
    if not windows:
        return None
    this_year = datetime.now().year
    years = sorted(windows)
    hl = highlight if highlight in windows else this_year     # año destacado

    fig = plt.figure(figsize=(17, 9.5), facecolor=PAPER_COLOR)
    ax = fig.add_subplot(111, facecolor=BG_COLOR)

    x_max = max(w[0][-1] for w in windows.values())
    cur = windows.get(this_year)
    x_today = cur[0][-1] if cur is not None else None
    ends = {}

    # Promedio de los años completos (no incluye el año en curso)
    mean_curve = None
    if show_mean or ghost:
        grid = np.arange(0, x_max + 1)
        full = [np.interp(grid, w[0], w[1], right=np.nan) for y, w in windows.items()
                if y != this_year and y not in mean_exclude and w[0][-1] >= x_max * 0.9]
        if len(full) >= 2:
            M = np.vstack(full)
            ok = np.isfinite(M).all(axis=0)          # solo donde todos los años tienen dato
            n_ok = int(ok.sum()) if ok.all() else int(np.argmin(ok))
            if n_ok >= 2:
                mean = mean_curve = M[:, :n_ok].mean(axis=0)
            if n_ok >= 2 and show_mean:
                ax.plot(grid[:n_ok], mean, color=MEAN_COLOR, linewidth=2.4, linestyle=(0, (5, 3)),
                        alpha=0.85, zorder=6)
                ends["Prom."] = (grid[n_ok - 1], mean[-1], MEAN_COLOR,
                                 f" Promedio {len(full)} años ({mean[-1]:+.1f}%)")

    # Modo fantasma: semidestaca los años que, en promedio, más se alejan de la curva media
    semi = set()
    if ghost and n_outliers > 0 and mean_curve is not None:
        grid = np.arange(len(mean_curve))
        dist = {}
        for y, (x, r) in windows.items():
            if y == hl:
                continue
            m = grid <= x[-1]                        # años incompletos: solo el tramo que tienen
            if m.sum() >= 2:
                dist[y] = np.abs(np.interp(grid[m], x, r) - mean_curve[m]).mean()
        semi = set(sorted(dist, key=dist.get, reverse=True)[:n_outliers])

    # Colores: en modo fantasma solo los usan los semidestacados, así salen bien distintos entre sí
    ranked = sorted(semi) if ghost else [y for y in years if y != hl]
    # Toda la paleta, sin los colores parecidos al del año en curso; si hay más años que colores, se repiten
    pal = [c for c in get_line_colors(40)
           if np.linalg.norm(np.array(to_rgb(c)) - np.array(to_rgb(CURRENT_COLOR))) > 0.45]
    color_of = {y: pal[i % len(pal)] for i, y in enumerate(ranked)}
    color_of[hl] = CURRENT_COLOR

    for y in years:
        x, r = windows[y]
        is_cur = y == hl
        if ghost and not is_cur and y not in semi:
            if ghost_halo:                           # dos trazos anchos y tenues bajo la línea
                for hw, ha_ in ((7.0, 0.18), (3.5, 0.30)):
                    ax.plot(x, r, color='#b4b4e6', linewidth=hw, alpha=ghost_alpha * ha_,
                            zorder=2.5, solid_capstyle='round')
            ax.plot(x, r, color='#8a8aa0', linewidth=1.0, alpha=ghost_alpha, zorder=3)
            continue                                 # sin etiqueta
        lw, al, z = (4.0, 1.0, 8) if is_cur else ((2.0, 0.7, 5) if ghost else (1.9, 0.85, 4))
        ax.plot(x, r, color=color_of[y], linewidth=lw, alpha=al, zorder=z)
        ends[y] = (x[-1], r[-1], color_of[y], f" {y} ({r[-1]:+.1f}%)")

    # Línea "hoy": cuánto llevaba cada año en el mismo punto de la ventana
    if x_today is not None and len(windows) > 1:
        ax.axvline(x_today, color=color_of.get(this_year, CURRENT_COLOR), linestyle=(0, (3, 3)), linewidth=1.2, alpha=0.6, zorder=3)
        for y in years:
            if y == this_year or y not in ends:
                continue
            x, r = windows[y]
            if x[-1] >= x_today:
                v = float(np.interp(x_today, x, r))
                ax.scatter([x_today], [v], color=color_of[y], s=46, zorder=7, edgecolor=BG_COLOR, linewidth=0.8)

    ax.axhline(0, color='#ff5c6c', linestyle='--', linewidth=1.2, alpha=0.75, zorder=2)
    ylo, yhi = ax.get_ylim()
    ax.axhspan(ylo, 0, color='#ff5c6c', alpha=0.04, zorder=0)
    ax.axhspan(0, yhi, color='#2ee66b', alpha=0.03, zorder=0)
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(0, x_max)
    ax.margins(x=0)

    # Eje X: inicios de mes contando desde la fecha de arranque
    base = pd.Timestamp(_safe_date(2001, *start_md))          # año neutro (no bisiesto) solo para los rótulos
    ticks, labels = [], []
    for k in range(0, 13):
        t = (base + pd.DateOffset(months=k)).replace(day=1) if start_md[1] != 1 else base + pd.DateOffset(months=k)
        off = (t - base).days
        if 0 <= off <= x_max:
            ticks.append(off)
            labels.append(f"{t.day} {MESES[t.month - 1]}" if start_md[1] != 1 or k == 0 else MESES[t.month - 1])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=0, color=TEXT_COLOR, fontsize=12)
    ax.tick_params(axis='y', colors=TEXT_COLOR, labelsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
    ax.grid(True, color=GRID_COLOR, linestyle=':', linewidth=0.5, alpha=0.3)
    for sp in ax.spines.values():
        sp.set_color((1, 1, 1, 0.25))

    # Etiquetas a la derecha, con conectores hacia el final de cada línea
    fs = _label_fontsize(len(ends))
    lx = x_max * 1.04
    texts = []
    for key, (ex, ey, col, lbl) in ends.items():
        t = ax.text(lx, ey, lbl, color=col, fontsize=fs * (1.15 if key == hl else 1.0),
                    fontweight='bold', va='center', ha='left', zorder=9,
                    bbox=dict(facecolor=BG_COLOR, alpha=0.9, edgecolor='none', pad=1))
        t.set_gid(key)
        texts.append(t)
    ax.set_xlim(0, x_max * 1.0)

    sm, sd = start_md
    em, ed = end_md
    fig.suptitle(
        f"{NOMBRES_INDICES.get(name, name)}: comparación interanual, {_periodo(years, mean_exclude, (em, ed) < (sm, sd))}\n"
        f"Retorno acumulado del {sd} de {MESES_LARGOS[sm - 1]} al {ed} de {MESES_LARGOS[em - 1]}"
        f"{', índice de precios sin dividendos' if name in NOMBRES_INDICES else ''}",
        fontsize=22, color=TEXT_COLOR, fontweight='bold', y=0.96)
    fig.text(0.5, 0.5, "@MTaurus_ok", fontsize=90, color=(140 / 255, 140 / 255, 180 / 255, 0.09),
             ha='center', va='center', rotation=30, zorder=999)

    plt.tight_layout()
    _avoid_title_overlap(fig, ax)
    notas = []
    if hl in windows:
        notas.append(f"En amarillo: {hl}.")
    if semi:
        notas.append("En color: " + ("el año que más se aleja" if len(semi) == 1 else f"los {len(semi)} años que más se alejan")
                     + " del promedio (distancia media diaria).")
    if ghost:
        notas.append("En gris: los demás años.")
    notas.append("Datos: Yahoo Finance.")
    fig.text(0.5, -0.005, " ".join(notas), fontsize=13, color=TEXT_COLOR, alpha=0.8, ha='center', va='top')
    _spread_labels(fig, ax, texts, relayout=False)
    for t in texts:
        ex, ey, col, _ = ends[t.get_gid()]
        lx_, ly_ = t.get_position()
        ax.annotate('', xy=(ex, ey), xytext=(lx_ - x_max * 0.004, ly_), xycoords='data',
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.8, alpha=0.6, shrinkA=0, shrinkB=0),
                    zorder=3, annotation_clip=False)

    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor=PAPER_COLOR)
    plt.close(fig)
    return output_path


def run_seasonal(ticker, start="01-01", end="12-31", n_years=5, ticker2=None, factor=1.0,
                 show_mean=True, years=None, output_path="seasonal_plot.png",
                 highlight=None, ghost=False, n_outliers=0,
                 ghost_alpha=0.22, ghost_halo=False):
    """start/end: 'MM-DD' o 'DD/MM'. years: lista explícita de años; si no, los últimos n_years con datos."""
    ticker = ticker.strip().upper()
    if ticker == "SPX":
        ticker = "^GSPC"                          # en Yahoo el S&P 500 es ^GSPC (datos desde fines de 1927)
    sm_sd, em_ed = _parse_md(start, (1, 1)), _parse_md(end, (12, 31))
    this_year = datetime.now().year
    cand = sorted(years, reverse=True) if years else list(range(this_year, this_year - 101, -1))
    first = min(cand + ([highlight] if highlight else [])) - 1
    tks = [ticker] + ([ticker2.strip().upper()] if ticker2 else [])
    df = fetch_data(tks, f"{max(first, 1900)}-01-01")
    if df.empty or ticker not in df.columns:
        return None
    if ticker2:
        t2 = tks[1]
        if t2 not in df.columns:
            return None
        df = df[[ticker, t2]].dropna()           # solo ruedas con dato en ambos
        series, name = df[ticker] / df[t2] * float(factor), f"{ticker} / {t2}"
    else:
        series, name = df[ticker], ticker

    windows = {}
    for y in cand:
        w = seasonal_windows(series, sm_sd, em_ed, [y])
        if w:
            windows.update(w)
        if not years and len(windows) >= n_years:
            break
    extra = ()
    if highlight and highlight not in windows:      # se agrega al gráfico, sin alterar el promedio
        w = seasonal_windows(series, sm_sd, em_ed, [highlight])
        if w:
            windows.update(w)
            extra = (highlight,)
    return plot_seasonal(series, name, sm_sd, em_ed, windows, show_mean=show_mean, output_path=output_path,
                         highlight=highlight, mean_exclude=extra, ghost=ghost, n_outliers=n_outliers,
                         ghost_alpha=ghost_alpha, ghost_halo=ghost_halo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--ticker', required=True)
    ap.add_argument('--ticker2', default=None)
    ap.add_argument('--factor', type=float, default=1.0)
    ap.add_argument('--start', default='01-01', help="MM-DD (p. ej. 01-01) o DD/MM")
    ap.add_argument('--end', default='12-31')
    ap.add_argument('--n_years', type=int, default=5)
    ap.add_argument('--years', nargs='*', type=int, default=None)
    ap.add_argument('--no_mean', action='store_true')
    ap.add_argument('--highlight', type=int, default=None)
    ap.add_argument('--ghost', action='store_true')
    ap.add_argument('--n_outliers', type=int, default=0)
    ap.add_argument('--ghost_alpha', type=float, default=0.22)
    ap.add_argument('--ghost_halo', action='store_true')
    a = ap.parse_args()
    p = run_seasonal(a.ticker, a.start, a.end, a.n_years, a.ticker2, a.factor, not a.no_mean, a.years, highlight=a.highlight, ghost=a.ghost, n_outliers=a.n_outliers,
                     ghost_alpha=a.ghost_alpha, ghost_halo=a.ghost_halo)
    if p:
        print(os.path.abspath(p))
