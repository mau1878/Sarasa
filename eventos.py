"""
eventos.py
==========
Eventos corporativos (splits, dividendos, cupones/amortizaciones) y cálculo de
retorno total para series de BYMA. Sin dependencias de Streamlit ni de red.

Fecha ex según plazo de liquidación del contado normal (R = fecha de registro):
  T+1 (R desde 28/05/2024): ex = R
  T+2 (R desde 01/09/2017): ex = 1 rueda antes de R
  T+3 (antes):              ex = 2 ruedas antes de R
(El corte de 2017 es aproximado; verificar si hay eventos pegados a esa fecha.)
Las ruedas se toman de la propia serie de precios: no hace falta tabla de feriados.

Las fuentes (Data912) traen algunos splits ya ajustados y otros no, así que cada
split se aplica solo si el salto de precio está presente en la serie.
"""
import math

import numpy as np
import pandas as pd

INICIO_T1 = pd.Timestamp("2024-05-28")
INICIO_T2 = pd.Timestamp("2017-09-01")
UMBRAL_SALTO_SIN_EXPLICAR = 0.35

COLUMNAS = ["ticker", "tipo", "fecha", "tipo_fecha", "valor", "moneda", "base", "fuente", "nota"]


def plazo(fecha_registro):
    if fecha_registro >= INICIO_T1:
        return 1
    return 2 if fecha_registro >= INICIO_T2 else 3


def fecha_ex(fecha, tipo_fecha, ruedas):
    """Rueda en la que el precio deja de incluir el derecho. None si cae fuera de la serie.

    tipo_fecha: 'ex' | 'registro' | 'pago' (pago = fecha contractual de cupón)."""
    fecha = pd.Timestamp(fecha)
    if len(ruedas) == 0 or fecha <= ruedas[0] or fecha > ruedas[-1]:
        return None
    if tipo_fecha == "ex":
        return ruedas[ruedas.searchsorted(fecha)]
    if tipo_fecha == "registro":
        pos = ruedas.searchsorted(fecha, side="right") - 1
    elif tipo_fecha == "pago":
        # pago efectivo: primera rueda >= fecha; registro: la rueda anterior
        pos = ruedas.searchsorted(fecha) - 1
    else:
        raise ValueError(f"tipo_fecha desconocido: {tipo_fecha}")
    if pos < 0:
        return None
    pos_ex = pos - (plazo(ruedas[pos]) - 1)
    return ruedas[pos_ex] if pos_ex > 0 else None


def cargar_eventos(path):
    df = pd.read_csv(path, comment="#")
    df["fecha"] = pd.to_datetime(df["fecha"])
    df["ticker"] = df["ticker"].str.upper().str.replace(".BA", "", regex=False)
    return df


def eventos_cedear(ticker, splits_dict):
    """Convierte el diccionario SPLITS de data_sources (cambios de ratio) a eventos."""
    clave = f"{ticker}.BA"
    if clave not in splits_dict:
        return pd.DataFrame(columns=COLUMNAS)
    r = splits_dict[clave]
    if isinstance(r, tuple):
        fecha, ratio = "2023-11-03", r[0] / r[1]
    else:
        fecha, ratio = ("2025-08-19" if ticker == "ECOG" else "2024-01-23"), r
    if ratio == 1:
        return pd.DataFrame(columns=COLUMNAS)
    return pd.DataFrame([[ticker, "split", pd.Timestamp(fecha), "ex", ratio, "", "", "data_sources.SPLITS", ""]],
                        columns=COLUMNAS)


def id_bono(ticker, cashflows):
    """(id en cashflows, moneda de la serie de precios) o None.
    AL30 -> ('AL30D','ARS'); AL30D / AL30C -> ('AL30D','USD'); TO26 -> ('TO26','ARS')."""
    ids = set(cashflows["Bono"])
    if ticker in ids:
        clase = cashflows.loc[cashflows["Bono"] == ticker, "Clase"].iloc[0]
        return ticker, ("USD" if clase in ("Soberanos HD", "Bopreales") else "ARS")
    if ticker + "D" in ids:
        return ticker + "D", "ARS"
    if ticker.endswith("C") and ticker[:-1] + "D" in ids:
        return ticker[:-1] + "D", "USD"
    return None


def eventos_bono(ticker, cashflows):
    """Cupones + amortizaciones como 'dividendos' (por 100 VN, igual que el precio)."""
    info = id_bono(ticker, cashflows)
    if info is None:
        return None
    ident, _ = info
    filas = cashflows[cashflows["Bono"] == ident]
    clase = filas["Clase"].iloc[0]
    if clase in ("BONCER", "Dollar Linked") and len(filas) > 1:
        raise ValueError(f"{ticker}: {clase} con pagos intermedios todavía no soportado "
                         "(el cashflow necesita CER / tipo de cambio).")
    moneda = "USD" if clase in ("Soberanos HD", "Bopreales") else "ARS"
    return pd.DataFrame({
        "ticker": ticker, "tipo": "cupon", "fecha": pd.to_datetime(filas["Fecha"]),
        "tipo_fecha": "pago", "valor": filas["Cashflow"].astype(float), "moneda": moneda,
        "base": "nominal", "fuente": "cashflows_bonos.csv", "nota": "",
    })[COLUMNAS]


def ajustar(precio, eventos, moneda_precio="ARS", fx=None, desde=None, hasta=None):
    """
    precio: Series de cierres SIN reinvertir (índice de ruedas).
    eventos: DataFrame con COLUMNAS. fx: Series ARS por USD (si hay cruce de monedas).

    desde / hasta: rango graficado; los avisos se limitan a él (el ajuste usa toda la serie).

    Devuelve (df, log, avisos). df: 'precio' (ajustado solo por splits) y
    'total' (además reinvierte dividendos/cupones al cierre ex).
    """
    precio = precio.dropna().sort_index()
    ruedas = precio.index
    f_split = pd.Series(1.0, index=ruedas)
    f_pago = pd.Series(1.0, index=ruedas)
    log, avisos, explicadas = [], [], set()
    splits = []  # (ex, ratio, ya_ajustado_en_fuente)

    def anotar(ev, ex, estado, **extra):
        log.append({"ticker": ev.ticker, "tipo": ev.tipo, "fecha": ev.fecha.date(),
                    "fecha_ex": ex.date(), "valor": ev.valor, "fuente": ev.fuente,
                    "estado": estado, **extra})

    for ev in eventos[eventos["tipo"] == "split"].itertuples():
        ex = fecha_ex(ev.fecha, ev.tipo_fecha, ruedas)
        if ex is None:
            continue
        i = ruedas.get_loc(ex)
        salto = precio.iloc[i] / precio.iloc[i - 1]
        ratio = float(ev.valor)
        presente = abs(math.log(salto * ratio)) < abs(math.log(salto))
        explicadas.add(ex)
        splits.append((ex, ratio, not presente))
        if presente:
            f_split.iloc[:i] /= ratio
        estado = "aplicado" if presente else "ya venía ajustado en la fuente"
        if abs(math.log(ratio)) < math.log(1.3):
            estado += " (ratio chico: verificar)"
        anotar(ev, ex, estado, salto_observado=salto - 1)

    for ev in eventos[eventos["tipo"] != "split"].itertuples():
        ex = fecha_ex(ev.fecha, ev.tipo_fecha, ruedas)
        if ex is None:
            continue
        i = ruedas.get_loc(ex)
        monto = float(ev.valor)
        if ev.base == "actual":   # p. ej. Yahoo: expresado en acciones de hoy
            monto *= np.prod([r for d, r, pre in splits if d > ex and not pre])
        else:                     # nominal, como se anunció
            monto /= np.prod([r for d, r, pre in splits if d > ex and pre])
        if ev.moneda != moneda_precio:
            if fx is None or pd.isna(fx.reindex(ruedas).ffill().get(ex, np.nan)):
                if desde is None or ex > pd.Timestamp(desde):
                    avisos.append(f"{ev.ticker}: sin tipo de cambio para el pago del {ev.fecha.date()}; se omitió.")
                continue
            tc = fx.reindex(ruedas).ffill()[ex]
            monto = monto * tc if moneda_precio == "ARS" else monto / tc
        p_ex, p_prev = precio.iloc[i], precio.iloc[i - 1]
        f_pago.iloc[:i] *= p_ex / (p_ex + monto)
        explicadas.add(ex)
        anotar(ev, ex, "aplicado", salto_observado=p_ex / p_prev - 1, salto_teorico=-monto / p_prev)

    df = pd.DataFrame({"precio": precio * f_split})
    df["total"] = df["precio"] * f_pago

    p = df["precio"]
    saltos = p.pct_change()
    for d, s in saltos[saltos.abs() > UMBRAL_SALTO_SIN_EXPLICAR].items():
        # solo los saltos que afectan al gráfico: posteriores al primer día mostrado
        if desde is not None and d <= pd.Timestamp(desde):
            continue
        if hasta is not None and d > pd.Timestamp(hasta):
            continue
        if d not in explicadas:
            dias = (d - ruedas[ruedas.get_loc(d) - 1]).days
            avisos.append(f"Salto de {s:+.0%} el {d.date()} sin evento cargado (¿split o dato erróneo?); "
                          f"{dias} días desde el dato anterior.")
    return df, pd.DataFrame(log), avisos
