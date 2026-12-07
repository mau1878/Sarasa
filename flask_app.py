"""
Entrada Flask para Vercel. Convive con app.py (Streamlit Share): ambos usan los mismos módulos.
Local:  python flask_app.py   → http://localhost:5000
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# En Vercel solo /tmp es escribible: matplotlib, yfinance y los "output/" relativos van ahí.
if os.environ.get("VERCEL"):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    os.environ.setdefault("HOME", "/tmp")
    os.chdir("/tmp")

import matplotlib
matplotlib.use("Agg")

from flask import Flask, render_template, request, send_file, abort

from heatmap_script import run_heatmap
from drawdown_plot import run_drawdown
from seasonal_plot import run_seasonal
from performance_plot import run_performance, QUICK_PERIODS

app = Flask(__name__, template_folder=os.path.join(ROOT, "templates"))

SOURCES = ["yfinance", "analisistecnico", "iol", "byma", "stooq", "auto"]


def _year(v):
    return int(v) if v and v.strip().isdigit() else None


def _png(path):
    if not path or not os.path.isfile(path):
        abort(404, "No se pudo generar el gráfico (¿ticker sin datos?)")
    return send_file(os.path.abspath(path), mimetype="image/png", max_age=600)


@app.get("/")
def index():
    return render_template("index.html", sources=SOURCES, periods=QUICK_PERIODS)


@app.get("/chart/heatmap")
def chart_heatmap():
    a = request.args
    return _png(run_heatmap(
        a.get("ticker", "^MERV").upper(),
        start_year=_year(a.get("start_year")),
        source=a.get("source", "yfinance"),
        second_ticker=a.get("second_ticker") or None,
        apply_ccl=a.get("ccl") == "1",
    ))


@app.get("/chart/drawdown")
def chart_drawdown():
    a = request.args
    return _png(run_drawdown(
        a.get("ticker", "SPY").upper(),
        start_year=_year(a.get("start_year")),
        from_last_ath=a.get("from_ath") == "1",
    ))


@app.get("/chart/seasonal")
def chart_seasonal():
    a = request.args
    n = a.get("n_years", "5")
    return _png(run_seasonal(
        a.get("ticker", "SPY"),
        start=a.get("start") or "01-01",
        end=a.get("end") or "12-31",
        n_years=int(n) if n.isdigit() else 5,
        ticker2=a.get("second_ticker") or None,
        output_path="seasonal_plot.png",
    ))


@app.get("/chart/performance")
def chart_performance():
    a = request.args
    tickers = [t.strip().upper() for t in a.get("tickers", "").split(",") if t.strip()]
    if not tickers:
        abort(400, "Faltan tickers")
    return _png(run_performance(
        tickers,
        period=a.get("period", "YTD"),
        group_name=a.get("group_name") or "Activos",
        ccl_adjust=a.get("ccl") == "1",
    ))


if __name__ == "__main__":
    app.run(debug=True)
