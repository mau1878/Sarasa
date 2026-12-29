"""Conversión de series de precios entre moneda nominal, dólares CCL y pesos constantes (IPC INDEC)."""
import pandas as pd

import data_sources


def convertir(datos, moneda_origen, destino):
    """datos: Series o DataFrame indexado por fecha, todo en moneda_origen ('ARS' | 'USD').
    destino: 'nominal' | 'usd' | 'ars' | 'real' (pesos constantes)."""
    if destino == "nominal" or len(datos) == 0:
        return datos
    quiere_usd = destino == "usd"
    if (moneda_origen == "USD") != quiere_usd:
        ccl = data_sources.get_ccl_series(datos.index)
        if ccl.empty or ccl.isna().all():
            raise ValueError("No se pudo obtener el CCL.")
        ccl = ccl.ffill().bfill()
        datos = datos.div(ccl, axis=0) if quiere_usd else datos.mul(ccl, axis=0)
    if destino == "real":
        cpi = data_sources.cargar_cpi("AR")
        if cpi.empty:
            raise ValueError("No se pudo cargar el IPC.")
        datos = datos.div(cpi.reindex(datos.index, method="ffill"), axis=0)
    return datos


def nota_ipc(hasta):
    """Aclaración si el final del período usa IPC estimado (todavía sin dato oficial)."""
    real = data_sources.cpi_ultima_fecha_real("AR")
    if real is not None and pd.Timestamp(hasta).to_period("M") > pd.Timestamp(real).to_period("M"):
        return f"IPC oficial hasta {pd.Timestamp(real):%m/%Y}; después, estimado"
    return None
