"""
Completa data/eventos.csv con dividendos y splits de Yahoo para las acciones de
tickers/tickersarg.csv. No pisa las filas cargadas a mano (fuente != 'yfinance'),
que tienen prioridad sobre las de Yahoo cercanas (+-7 días).

    python actualizar_eventos.py            # todos
    python actualizar_eventos.py GGAL BYMA  # algunos
"""
import sys

import pandas as pd
import yfinance as yf

RUTA = "data/eventos.csv"


def main(tickers):
    with open(RUTA, encoding="utf-8") as f:
        encabezado = "".join(l for l in f if l.startswith("#"))
    actual = pd.read_csv(RUTA, comment="#", parse_dates=["fecha"])
    nuevas = []
    for t in tickers:
        try:
            acc = yf.Ticker(f"{t}.BA").actions
        except Exception as e:
            print(f"{t}: error {e}")
            continue
        for fecha, fila in acc.iterrows():
            fecha = pd.Timestamp(fecha).tz_localize(None).normalize()
            for col, tipo in (("Dividends", "dividendo"), ("Stock Splits", "split")):
                valor = fila.get(col, 0)
                if valor > 0:
                    nuevas.append([t, tipo, fecha, "ex", valor,
                                   "ARS" if tipo == "dividendo" else "",
                                   "actual" if tipo == "dividendo" else "", "yfinance", ""])
        print(f"{t}: {len(acc)} eventos")
    nuevas = pd.DataFrame(nuevas, columns=actual.columns)
    if nuevas.empty:
        return
    manual = actual[actual["fuente"] != "yfinance"]
    previas = actual[(actual["fuente"] == "yfinance") & ~actual["ticker"].isin(nuevas["ticker"])]

    def repetida(n):
        m = manual[(manual["ticker"] == n["ticker"]) & (manual["tipo"] == n["tipo"])]
        return ((m["fecha"] - n["fecha"]).abs() <= pd.Timedelta(days=7)).any()

    nuevas = nuevas[~nuevas.apply(repetida, axis=1)]
    final = pd.concat([manual, previas, nuevas]).sort_values(["ticker", "fecha"])
    with open(RUTA, "w", encoding="utf-8", newline="") as f:
        f.write(encabezado)
        final.to_csv(f, index=False, date_format="%Y-%m-%d")


if __name__ == "__main__":
    args = [a.upper().replace(".BA", "") for a in sys.argv[1:]]
    if not args:
        args = [t.replace(".BA", "") for t in pd.read_csv("tickers/tickersarg.csv")["ticker"]]
    main(args)
