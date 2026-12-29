"""Históricos de Data912 (acciones, CEDEARs y bonos de BYMA). Vienen crudos o ajustados a medias."""
import pandas as pd
import requests
import streamlit as st

BASE = "https://data912.com/historical"


@st.cache_data(ttl=3600, show_spinner=False)
def cierres(ticker, clases=("stocks", "cedears", "bonds")):
    """Series de cierres (índice = fecha). Vacía si no está en ninguna clase.
    Los errores de red se propagan (y así no quedan cacheados)."""
    ticker = ticker.upper().replace(".BA", "")
    for clase in clases:
        r = requests.get(f"{BASE}/{clase}/{ticker}", timeout=20,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code in (400, 404, 422):
            continue
        r.raise_for_status()
        datos = r.json()
        if isinstance(datos, list) and datos:
            df = pd.DataFrame(datos)
            s = pd.Series(df["c"].astype(float).values, index=pd.to_datetime(df["date"]), name=ticker)
            s = s[s > 0]
            return s[~s.index.duplicated(keep="last")].sort_index()
    return pd.Series(dtype=float, name=ticker)
