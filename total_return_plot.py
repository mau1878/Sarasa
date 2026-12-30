"""Retorno total (con dividendos / cupones) vs. precio, para acciones, CEDEARs y bonos de BYMA."""
import os
from datetime import date

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

import data912
import data_sources
import eventos
from monedas import convertir, nota_ipc
from mtaurus_style import (BG_COLOR, PAPER_COLOR, TEXT_COLOR, TICK_COLOR, GRID_COLOR,
                           WATERMARK_COLOR, ZERO_LINE_COLOR)

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CASHFLOWS_URL = "https://raw.githubusercontent.com/mau1878/inflacion/refs/heads/main/cashflows_bonos.csv"
COMPARAR = "USD CCL vs pesos constantes"
MONEDAS = ["Pesos", "Dólares (CCL)", "Pesos constantes (IPC)", COMPARAR]
_DESTINO = {"Pesos": "ars", "Dólares (CCL)": "usd", "Pesos constantes (IPC)": "real"}


def _cashflows():
    try:
        return pd.read_csv(CASHFLOWS_URL)
    except Exception:
        return pd.read_csv(os.path.join(DIR, "cashflows_bonos.csv"))


RESPALDO = ("iol", "analisistecnico", "byma")
HUECO_MAXIMO = 15   # días corridos sin cotización que ya no se explican por feriados


def hueco_maximo(serie, desde=None, hasta=None):
    """Mayor tramo sin datos (días) dentro del rango, contando los extremos."""
    hoy = pd.Timestamp.today().normalize()
    hasta = min(pd.Timestamp(hasta).normalize(), hoy) if hasta is not None else hoy
    desde = pd.Timestamp(desde).normalize() if desde is not None else serie.index[0]
    dentro = serie.index[(serie.index >= desde - pd.Timedelta(days=HUECO_MAXIMO)) & (serie.index <= hasta)]
    if len(dentro) == 0:
        return 10_000
    primero = max((dentro[0] - desde).days, 0)
    entre = pd.Series(dentro).diff().dt.days.max() if len(dentro) > 1 else 0
    return max(primero, 0 if pd.isna(entre) else entre, (hasta - dentro[-1]).days)


def _precios(ticker, clases, desde=None, hasta=None):
    """(serie de cierres, fuente). Data912 primero; si no tiene el ticker, las otras fuentes de la app.
    'CCL' es el dólar contado con liqui como activo y '^MERV' el índice."""
    hoy = pd.Timestamp.today().normalize()
    if ticker == "CCL":
        return data_sources.get_ccl_series(pd.bdate_range("2015-01-01", hoy)).dropna(), "CCL implícito"
    if not ticker.startswith("^"):
        try:
            s = data912.cierres(ticker, clases)
        except Exception:
            s = pd.Series(dtype=float)
        if not s.empty:
            return s, "Data912"
    fuentes = ("auto",) if ticker.startswith("^") else RESPALDO
    mejor = (None, None, None)   # (hueco, serie, fuente)
    for f in fuentes:
        df = data_sources.fetch_price_series(ticker, date(2015, 1, 1), hoy.date(), source=f)
        if df.empty:
            continue
        s = df.iloc[:, 0].astype(float)
        idx = pd.to_datetime(s.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s.index = idx.normalize()
        s = s[s > 0]
        s = s[~s.index.duplicated(keep="last")].sort_index()
        hueco = hueco_maximo(s, desde, hasta)
        if mejor[0] is None or hueco < mejor[0]:
            mejor = (hueco, s, "Yahoo" if f == "auto" else f)
        if hueco <= HUECO_MAXIMO:
            break
    if mejor[1] is None:
        return pd.Series(dtype=float), None
    return mejor[1], mejor[2]


def _serie(ticker, cashflows, manuales, desde=None, hasta=None):
    """(df precio/total en la moneda propia, moneda, log, avisos) de un ticker."""
    bono = eventos.id_bono(ticker, cashflows)
    precio, fuente = _precios(ticker, ("bonds",) if bono else ("stocks", "cedears", "bonds"),
                             desde, hasta)
    if precio.empty:
        raise ValueError(f"{ticker}: ninguna fuente devolvió datos.")
    fx, moneda = None, "ARS"
    if bono:
        ident, moneda = bono
        ev = eventos.eventos_bono(ticker, cashflows)
        if moneda == "ARS" and (ev["moneda"] == "USD").any():
            usd = data912.cierres(ident, ("bonds",))
            fx = (precio / usd).dropna()     # MEP implícito del propio bono
    else:
        propios = manuales[manuales["ticker"] == ticker]
        cedear = eventos.eventos_cedear(ticker, data_sources.SPLITS)
        manual = propios[propios["tipo"] == "split"]
        for _, c in cedear.iterrows():   # se suma salvo que ya esté cargado a mano
            if not ((manual["fecha"] - c["fecha"]).abs() <= pd.Timedelta(days=30)).any():
                propios = pd.concat([propios, c.to_frame().T.infer_objects()])
        ev = propios
        if (ev["moneda"] == "USD").any():
            fx = data_sources.get_ccl_series(precio.index)
    if desde is not None:   # base del gráfico: última rueda <= desde
        previas = precio.index[precio.index <= pd.Timestamp(desde)]
        desde = previas[-1] if len(previas) else precio.index[0]
    df, log, avisos = eventos.ajustar(precio, ev, moneda, fx, desde, hasta)
    if not bono and ticker != "CCL" and not ticker.startswith("^") and not (ev["tipo"] == "dividendo").any():
        avisos.append(f"{ticker}: no hay dividendos cargados en data/eventos.csv; el total coincide con el precio.")
    if fuente not in ("Data912", "CCL implícito"):
        avisos.append(f"{ticker}: precios de {fuente} (no está en Data912).")
    return df, moneda, log, [a if a.startswith(ticker) else f"{ticker}: {a}" for a in avisos]


def run_total_return(tickers, start, end, moneda="Pesos", mostrar_precio=True):
    """Devuelve (ruta PNG | None, resumen, log de eventos, avisos)."""
    cashflows = _cashflows()
    manuales = eventos.cargar_eventos(os.path.join(DIR, "eventos.csv"))
    series, resumen, logs, avisos = {}, [], [], []
    comparar = moneda == COMPARAR
    destinos = [("usd", " USD"), ("real", " pesos const.")] if comparar else [(_DESTINO[moneda], "")]
    for t in tickers:
        t = t.strip().upper().replace(".BA", "")
        try:
            crudo, mon, log, av = _serie(t, cashflows, manuales, start, end)
            nuevas = {}
            for destino, sufijo in destinos:
                df = convertir(crudo, mon, destino).dropna()
                # base: último cierre anterior (o igual) a la fecha de inicio
                previas = df.index[df.index <= pd.Timestamp(start)]
                desde = previas[-1] if len(previas) else df.index[0]
                df = df.loc[desde:pd.Timestamp(end)]
                if len(df) < 2:
                    raise ValueError(f"{t}: sin datos en el rango.")
                pct = (df / df.iloc[0] - 1) * 100
                nuevas[t + sufijo] = pct
        except Exception as e:
            avisos.append(str(e))
            continue
        for nombre, pct in nuevas.items():
            series[nombre] = pct
            resumen.append({"Ticker": nombre, "Desde": pct.index[0].date(), "Hasta": pct.index[-1].date(),
                            "Precio %": round(pct["precio"].iloc[-1], 1),
                            "Total %": round(pct["total"].iloc[-1], 1)})
        if not log.empty:
            log = log[(log["fecha_ex"] > desde.date()) & (log["fecha_ex"] <= pct.index[-1].date())]
            logs.append(log)
        avisos += av
    log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()
    if not series:
        return None, pd.DataFrame(), log, avisos

    fig, ax = plt.subplots(figsize=(14, 8), facecolor=PAPER_COLOR)
    ax.set_facecolor(BG_COLOR)
    colores = plt.get_cmap("tab10").colors
    for i, (t, pct) in enumerate(series.items()):
        # al comparar monedas: mismo color por ticker, punteada = pesos constantes, sin líneas de solo precio
        c = colores[(i // 2 if comparar else i) % 10]
        ls = "--" if comparar and i % 2 else "-"
        ax.plot(pct.index, pct["total"], color=c, lw=2, ls=ls, label=f"{t} total {pct['total'].iloc[-1]:+.1f}%")
        if mostrar_precio and not comparar and not pct["total"].equals(pct["precio"]):
            ax.plot(pct.index, pct["precio"], color=c, lw=1.2, ls="--", alpha=0.75,
                    label=f"{t} solo precio {pct['precio'].iloc[-1]:+.1f}%")
    ax.axhline(0, color=ZERO_LINE_COLOR, lw=1)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:+,.0f}%"))
    ax.grid(color=GRID_COLOR)
    ax.tick_params(colors=TICK_COLOR)
    for s in ax.spines.values():
        s.set_color(GRID_COLOR)
    ax.legend(facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    desde = min(r["Desde"] for r in resumen)
    hasta = max(r["Hasta"] for r in resumen)
    nombres = dict.fromkeys(n.split(" ")[0] for n in series)
    if moneda in ("Pesos constantes (IPC)", COMPARAR) and nota_ipc(hasta):
        fig.text(0.99, 0.01, nota_ipc(hasta), color=TICK_COLOR, fontsize=9, ha="right")
    ax.set_title(f"Retorno total en BYMA: {', '.join(nombres)}\n{moneda} · {desde:%d/%m/%Y} a {hasta:%d/%m/%Y}",
                 color=TEXT_COLOR, fontsize=17, fontweight="bold")
    ax.text(0.5, 0.5, "MTaurus\nX: @MTaurus_ok", transform=ax.transAxes, ha="center", va="center",
            fontsize=42, color=WATERMARK_COLOR, rotation=30, fontweight="bold")
    fig.text(0.01, 0.01, "Fuente: Data912. Total: reinvierte dividendos/cupones brutos al cierre ex.",
             color=TICK_COLOR, fontsize=9)
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    os.makedirs("output", exist_ok=True)
    path = os.path.join("output", f"retorno_total_{'_'.join(nombres)}.png")
    fig.savefig(path, dpi=180, facecolor=PAPER_COLOR, bbox_inches="tight")
    plt.close(fig)
    return path, pd.DataFrame(resumen), log, avisos
