import streamlit as st
import plotly.graph_objs as go
import pandas as pd
import yfinance as yf
from merval_msci import yf_download
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime, timedelta

from returns_evolution_plot import run_returns_evolution
from performance_plot import run_performance
from drawdown_plot import run_drawdown
from top_ruedas_plot import run_top_days, METRICS as TOP_METRICS, PERIODS as TOP_PERIODS
from correlation_plot import run_correlation, DENDROGRAM_FILE, CLUSTERS_CSV_FILE
from portfolio_builder import render_portfolio_ui
from heatmap_script import run_heatmap
from inflation_adjusted_plot import (
    run_inflation_adjusted,
    compute_inflation_adjusted_df,
    build_plotly_figure,
    generate_matplotlib_plots,
)
from ratio_plot import run_ratio
from ratio_backtest import render_ratio_simulator
from distribution_plot import (
    run_histogram, run_period_ranking, run_streaks,
    run_average_changes, run_yearly_ranking, run_descriptive_stats, run_period_line,
)
import data_sources
from total_return_plot import run_total_return, MONEDAS as TR_MONEDAS
import stock_adjuster
import plotly.io as pio
import mtaurus_style
import os
import json
import os


st.set_page_config(page_title="MTaurus Charts", layout="wide")
mtaurus_style.inject_streamlit_font(st)  # carga la tipografía en el navegador (gráficos plotly)

# ---- Gráficos: imagen + enlace para abrirla en grande (útil en celular) ----
# Requiere .streamlit/config.toml con [server] enableStaticServing = true (sirve ./static en /app/static/).
import hashlib, shutil, glob
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Formatos para redes: se encuadra el PNG original en el lienzo pedido (relleno con el color de fondo), sin recortar.
FORMATOS_IMG = {
    "Original": None,
    "1:1 cuadrado (2400×2400)": (2400, 2400),
    "4:5 vertical (2400×3000)": (2400, 3000),
    "16:9 horizontal (3200×1800)": (3200, 1800),
}


def _a_formato(path, size):
    """Devuelve la ruta de una copia del PNG encuadrada en size=(ancho, alto), centrada, con márgenes del color de fondo."""
    from PIL import Image
    W, H = size
    img = Image.open(path).convert("RGB")
    margen = int(0.02 * min(W, H))   # aire mínimo alrededor
    esc = min((W - 2 * margen) / img.width, (H - 2 * margen) / img.height)
    img = img.resize((max(1, round(img.width * esc)), max(1, round(img.height * esc))), Image.LANCZOS)
    lienzo = Image.new("RGB", (W, H), mtaurus_style.PAPER_COLOR)
    lienzo.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    base, _ = os.path.splitext(path)
    out = f"{base}_{W}x{H}.png"
    lienzo.save(out, optimize=True)
    return out


def _ratio_formato():
    """Alto/ancho del formato elegido en esta sesión (None = original)."""
    try:
        size = FORMATOS_IMG.get(st.session_state.get("img_formato", "Original"))
    except Exception:
        return None
    return size[1] / size[0] if size else None


def _instalar_figsize_formato():
    """Hace que plt.figure / plt.subplots usen la proporción del formato elegido: se conserva el ancho de cada
    gráfico y se ajusta el alto, así el contenido llena el lienzo en vez de quedar con franjas vacías.
    Se consulta el formato de la sesión en cada llamada (no afecta a otras sesiones)."""
    import matplotlib.pyplot as plt
    if getattr(plt, "_mt_formato", False):
        return

    def _ajustar(kw):
        r = _ratio_formato()
        fs = kw.get("figsize")
        if r and fs:
            kw["figsize"] = (fs[0], fs[0] * r)
        return kw

    _fig, _sub = plt.figure, plt.subplots
    plt.figure = lambda *a, **kw: _fig(*a, **_ajustar(kw))
    plt.subplots = lambda *a, **kw: _sub(*a, **_ajustar(kw))

    # savefig(bbox_inches='tight') recorta el borde sobrante y cambia la proporción final. Antes de guardar se
    # mide el recorte y se corrige el alto de la figura (hasta 4 iteraciones) para que el PNG salga con la
    # proporción pedida y el encuadre final casi no tenga que agregar fondo.
    from matplotlib.figure import Figure
    _save = Figure.savefig

    def _savefig(self, *a, **kw):
        r = _ratio_formato()
        if r and kw.get("bbox_inches") == "tight":
            try:
                for _ in range(4):
                    bb = self.get_tightbbox(self.canvas.get_renderer())
                    falta = r * bb.width - bb.height          # pulgadas de alto que faltan (o sobran)
                    if abs(falta) < 0.01 * bb.height:
                        break
                    w, h = self.get_size_inches()
                    self.set_size_inches(w, max(1.0, h + falta))
            except Exception:
                pass   # si algo falla, se guarda igual y el encuadre final rellena
        return _save(self, *a, **kw)

    Figure.savefig = _savefig
    plt._mt_formato = True


_instalar_figsize_formato()


def show_chart(path):
    size = FORMATOS_IMG.get(st.session_state.get("img_formato", "Original"))
    if size and isinstance(path, str) and os.path.isfile(path):
        try:
            path = _a_formato(path, size)
        except Exception as e:
            st.caption(f"No se pudo cambiar el formato ({e}); se muestra el original.")
    st.image(path, width="stretch")
    try:
        if isinstance(path, str) and os.path.isfile(path):
            os.makedirs(STATIC_DIR, exist_ok=True)
            with open(path, "rb") as f:
                h = hashlib.md5(f.read()).hexdigest()[:12]
            name = f"chart_{h}{os.path.splitext(path)[1] or '.png'}"
            dst = os.path.join(STATIC_DIR, name)
            if not os.path.exists(dst):
                shutil.copyfile(path, dst)
            for old in sorted(glob.glob(os.path.join(STATIC_DIR, "chart_*")), key=os.path.getmtime, reverse=True)[30:]:
                os.remove(old)   # solo se conservan los últimos 30
            st.markdown(f'<a href="app/static/{name}" target="_blank" rel="noopener">🔍 Abrir en grande (pestaña nueva)</a>',
                        unsafe_allow_html=True)
    except Exception:
        pass

st.title("MTaurus – Chart Lab")

tool = st.sidebar.selectbox(
    "Módulo",
    [
        "Evolución de retornos",
        "Comparación interanual",
        "Performance",
        "Drawdown",
        "Intradía",
        "Top ruedas",
        "Correlación",
        "Formación de cartera",
        "Heatmap histórico",
        "Distribución (Histograma / Ranking / Rachas)",
        "Precio ajustado por inflación",
        "Calculadora de Inflación Histórica",
        "Ajustadora de Acciones por Inflación (Argentina)",
        "Ajustadora de Acciones por Inflación (EEUU)",
        "Cálculos Personalizados (Ratios)",
        "Análisis de Volatilidad",
        "Ratio entre activos",
        "Retorno total (Merval y bonos)",
    ],
)

st.sidebar.selectbox("Formato de imagen (PNG)", list(FORMATOS_IMG), key="img_formato",
                     help="Encuadra el gráfico en una proporción apta para redes (X/Twitter) sin recortarlo. "
                          "Se aplica a la vista y al enlace «Abrir en grande».")

FUENTES_DATOS = ["yfinance", "auto", "analisistecnico", "iol", "byma", "stooq"]

# ===================== Controles globales (paleta / CSV / splits / eventos) =====================
# Compartidos entre las 4 herramientas de "Ajustadora / Cálculos / Volatilidad",
# igual que en el script original (donde vivían en el sidebar, visibles siempre).
_HERRAMIENTAS_CON_CONTROLES_GLOBALES = {
    "Ajustadora de Acciones por Inflación (Argentina)",
    "Ajustadora de Acciones por Inflación (EEUU)",
    "Cálculos Personalizados (Ratios)",
    "Análisis de Volatilidad",
}

if tool in _HERRAMIENTAS_CON_CONTROLES_GLOBALES:
    stock_adjuster.init_session_state()

    st.sidebar.subheader("Paleta de colores de los gráficos")
    import seaborn as sns
    PALETAS_DISPONIBLES = {
        'Clásico': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'],
        'Deep (Seaborn)': sns.color_palette('deep', 10).as_hex(),
        'Muted (Seaborn)': sns.color_palette('muted', 10).as_hex(),
        'Bright (Seaborn)': sns.color_palette('bright', 10).as_hex(),
        'Pastel (Seaborn)': sns.color_palette('pastel', 10).as_hex(),
        'Colorblind (Seaborn)': sns.color_palette('colorblind', 10).as_hex(),
        'Dark (Seaborn)': sns.color_palette('dark', 10).as_hex(),
    }
    _paleta_sel = st.sidebar.selectbox(
        "Elegí la paleta de colores para las líneas de los gráficos:",
        list(PALETAS_DISPONIBLES.keys()), key='paleta_colores_select',
    )
    COLORS = PALETAS_DISPONIBLES[_paleta_sel]

    DATA_LINE_WIDTH = st.sidebar.slider(
        "Grosor de la línea de datos (precio/variación)",
        min_value=0.5, max_value=5.0, value=1.5, step=0.5, key="data_line_width",
    )

    st.sidebar.subheader("Extras del gráfico Matplotlib (PNG)")
    OPCIONES_PNG = {
        'grid': st.sidebar.checkbox("Grid sutil", True, key="png_grid"),
        'etiquetas_finales': st.sidebar.checkbox("Último valor ajustado/nominal al final de la línea", True, key="png_etiquetas_finales"),
        'etiquetas_iniciales': st.sidebar.checkbox("Valor inicial ajustado/nominal al comienzo de la línea", True, key="png_etiquetas_iniciales"),
        'etiqueta_promedio': st.sidebar.checkbox("Etiqueta en la línea del promedio", True, key="png_etiqueta_promedio"),
        'ath': st.sidebar.checkbox("Marcar el máximo real", True, key="png_ath"),
        'cagr': st.sidebar.checkbox("Recuadro con CAGR y distancia al máximo", True, key="png_cagr"),
        'recesiones': st.sidebar.checkbox("Sombrear recesiones NBER (solo EEUU/USD)", False, key="png_recesiones"),
        'pie': st.sidebar.checkbox("Pie con base del ajuste, último dato y fuente", True, key="png_pie"),
    }

    st.sidebar.subheader("Cargar datos personalizados desde CSV")
    _uploaded_files = st.sidebar.file_uploader(
        "Subir archivos CSV (deben tener columnas 'Date' y 'Close')",
        type=['csv'], accept_multiple_files=True, key='csv_uploader',
    )
    for _uf in _uploaded_files or []:
        _tk = _uf.name.lower().replace('_d.csv', '').replace('.csv', '').upper()
        try:
            _df = pd.read_csv(_uf, parse_dates=['Date'], index_col='Date')
            if 'Close' not in _df.columns:
                st.sidebar.error(f"El CSV {_uf.name} debe tener columna 'Close'.")
            else:
                st.session_state.uploaded_data[_tk] = _df[['Close']]
                st.sidebar.success(f"Datos cargados para {_tk} desde {_uf.name}")
        except Exception as _e:
            st.sidebar.error(f"Error al cargar {_uf.name}: {_e}")

    st.sidebar.subheader("Ajustes Manuales de Splits")
    _split_ticker = st.sidebar.text_input("Ticker para el split (ej: GLOB.BA):", key="custom_split_ticker_input")
    with st.sidebar.form(key="split_form"):
        _split_ratio = st.number_input("Ratio de split (ej: 3 para un split 3:1):", min_value=1.0, step=0.1, key="split_ratio_input")
        _split_date = st.date_input("Fecha del split:", min_value=datetime(2000, 1, 1).date(), max_value=datetime.now().date(), key="split_date_input")
        if st.form_submit_button("Agregar Split") and _split_ticker:
            st.session_state.custom_splits.append({"ticker": _split_ticker.strip().upper(), "ratio": _split_ratio, "date": _split_date})
            st.sidebar.success(f"Split agregado: {_split_ratio} en {_split_date} para {_split_ticker}")
    if st.session_state.custom_splits:
        st.sidebar.write("Splits Personalizados Agregados:")
        for _i, _split in enumerate(st.session_state.custom_splits):
            st.sidebar.write(f"Ticker: {_split['ticker']}, Ratio: {_split['ratio']}, Fecha: {_split['date']}")
            if st.sidebar.button(f"Eliminar Split {_i+1}", key=f"remove_split_{_i}"):
                st.session_state.custom_splits.pop(_i)
                st.rerun()

    st.sidebar.subheader("Eventos Personalizados")
    with st.sidebar.form(key="event_form"):
        _event_ticker = st.text_input("Ticker para el evento (ej: GLOB.BA):", key="event_ticker_input")
        _event_date = st.date_input("Fecha del evento:", min_value=datetime(2000, 1, 1).date(), max_value=datetime.now().date(), key="event_date_input")
        _event_desc = st.text_input("Descripción (ej: Ganancias Q4):", key="event_description_input")
        if st.form_submit_button("Agregar Evento") and _event_ticker and _event_desc:
            st.session_state.custom_events.append({"ticker": _event_ticker.strip().upper(), "date": _event_date, "description": _event_desc})
            st.sidebar.success(f"Evento agregado: {_event_desc} en {_event_date} para {_event_ticker}")
    if st.session_state.custom_events:
        st.sidebar.write("Eventos Personalizados Agregados:")
        for _i, _event in enumerate(st.session_state.custom_events):
            st.sidebar.write(f"Ticker: {_event['ticker']}, Evento: {_event['description']}, Fecha: {_event['date']}")
            if st.sidebar.button(f"Eliminar Evento {_i+1}", key=f"remove_event_{_i}"):
                st.session_state.custom_events.pop(_i)
                st.rerun()
else:
    COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

TICKERGROUPSFILE = "config/ticker_groups.json"
CORRELATIONFILE = "config/correlation_groups.json"
RATIOSFILE = "config/ratios.json"

def load_ticker_groups():
    if not os.path.exists(TICKERGROUPSFILE):
        return []
    with open(TICKERGROUPSFILE, "r", encoding="utf-8") as f:
        rawdata = json.load(f)
    processed = []
    if isinstance(rawdata, dict):
        for group_name, content in rawdata.items():
            tickers = []
            if isinstance(content, list):
                tickers = content
            elif isinstance(content, dict):
                tickers = list(content.keys())
            else:
                tickers = list(getattr(content, "keys", lambda: [])())
            tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
            if tickers:
                processed.append({"name": group_name, "tickers": list(dict.fromkeys(tickers))})
    return processed

def load_correlation_groups():
    """Load correlation groups: expected list of {'title': ..., 'tickers': [...] }."""
    if not os.path.exists(CORRELATIONFILE):
        return []
    with open(CORRELATIONFILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    groups = []
    if isinstance(data, list):
        for g in data:
            title = g.get("title")
            tickers = g.get("tickers") or []
            if title and tickers:
                groups.append(
                    {
                        "title": str(title),
                        "tickers": [t.strip().upper() for t in tickers if str(t).strip()],
                    }
                )
    return groups


def load_ratio_pairs():
    """Load predefined ratio pairs: list of {'main': ..., 'compare': ..., 'source': ...}."""
    if not os.path.exists(RATIOSFILE):
        return []
    with open(RATIOSFILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    pairs = []
    if isinstance(data, list):
        for r in data:
            main = r.get("main")
            compare = r.get("compare")
            source = (r.get("source") or "yfinance").lower()
            if main and compare:
                pairs.append(
                    {
                        "main": main.strip().upper(),
                        "compare": compare.strip().upper(),
                        "source": source,
                    }
                )
    return pairs




def fetch_data_yf_ratio(ticker, start_date, end_date):
    data = yf_download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if "Adj Close" in data.columns:
        col = "Adj Close"
    elif "Close" in data.columns:
        col = "Close"
    else:
        return pd.DataFrame()
    return data[[col]].rename(columns={col: "Adj Close"})


@st.cache_data(ttl=3600, show_spinner=False)
def get_ratio_prices(main_ticker, compare_ticker, start_year=None):
    """Descarga (con caché) los precios de ambos tickers alineados por fecha. Devuelve (serie_main, serie_comp) o None."""
    end_date = datetime.now()
    if start_year:
        start_date = datetime.strptime(f"{start_year}-01-01", "%Y-%m-%d")
    else:
        start_date = end_date - timedelta(days=365 * 5)

    # Only yfinance in this version (no IOL) to keep logic simple
    df_main = fetch_data_yf_ratio(main_ticker, start_date, end_date)
    df_comp = fetch_data_yf_ratio(compare_ticker, start_date, end_date)

    if df_main.empty or df_comp.empty:
        return None

    common_index = df_main.index.intersection(df_comp.index)
    if len(common_index) < 50:
        return None

    main_series = df_main.loc[common_index, "Adj Close"].dropna()
    comp_series = df_comp.loc[common_index, "Adj Close"].dropna()
    common_index = main_series.index.intersection(comp_series.index)
    if len(common_index) < 50:
        return None
    return main_series.loc[common_index], comp_series.loc[common_index]


def build_ratio_figure(main_ticker, compare_ticker, source="yfinance", start_year=None):
    prices = get_ratio_prices(main_ticker, compare_ticker, start_year)
    if prices is None:
        return None
    main_series, comp_series = prices

    ratio = main_series / comp_series

    ratio_mean = ratio.mean()
    ratio_std = ratio.std()
    rolling_mean = ratio.rolling(window=20).mean()
    rolling_std = ratio.rolling(window=20).std()
    upper_band = rolling_mean + 2 * rolling_std
    lower_band = rolling_mean - 2 * rolling_std
    upper_stat = ratio_mean + 2 * ratio_std
    lower_stat = ratio_mean - 2 * ratio_std

    fig = go.Figure()

    # Ratio
    fig.add_trace(
        go.Scatter(
            x=ratio.index,
            y=ratio,
            mode="lines",
            name=f"Ratio {main_ticker}/{compare_ticker}",
            line=dict(color="#40c0ff", width=2.2),
        )
    )

    # Rolling band (fill between)
    fig.add_trace(
        go.Scatter(
            x=upper_band.index,
            y=upper_band,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=lower_band.index,
            y=lower_band,
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(64, 192, 255, 0.12)",
            line=dict(width=0),
            showlegend=False,
            name="Banda Bollinger",
        )
    )

    # Static stats
    fig.add_trace(
        go.Scatter(
            x=[ratio.index[0], ratio.index[-1]],
            y=[ratio_mean, ratio_mean],
            mode="lines",
            name="Media",
            line=dict(color="#a0a0ff", dash="dash", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[ratio.index[0], ratio.index[-1]],
            y=[upper_stat, upper_stat],
            mode="lines",
            name="+2 Std",
            line=dict(color="#ff7070", dash="dot", width=1.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[ratio.index[0], ratio.index[-1]],
            y=[lower_stat, lower_stat],
            mode="lines",
            name="-2 Std",
            line=dict(color="#60d070", dash="dot", width=1.4),
        )
    )

    # Prices on secondary axis
    for series, name, color in [
        (main_series, main_ticker, "#ffaa60"),
        (comp_series, compare_ticker, "#c080ff"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                mode="lines",
                name=name,
                opacity=0.45,
                yaxis="y2",
                line=dict(color=color, width=1.6),
            )
        )

    fig.update_layout(
        title=f"Ratio Analysis: {main_ticker} vs {compare_ticker}",
        yaxis=dict(
            title=dict(text="Ratio", font=dict(color="#d0d0ff")),
            showgrid=True,
            gridcolor="rgba(120,120,140,0.28)",
            zerolinecolor="rgba(180,180,200,0.18)",
            tickfont=dict(color="#d0d0ff"),
        ),
        yaxis2=dict(
            title=dict(text="Price (Log)", font=dict(color="#d0d0ff")),
            overlaying="y",
            side="right",
            type="log",
            showgrid=False,
            tickfont=dict(color="#d0d0ff"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(35,35,55,0.65)",
            bordercolor="rgba(90,90,130,0.45)",
            borderwidth=1,
        ),
        template="plotly_dark",
        width=1600,
        height=800,
        plot_bgcolor="#0f0f1a",
        paper_bgcolor="#05050f",
        font=dict(color="#e0e0ff"),
    )

    fig.add_annotation(
        text="MTaurus - X: @mtaurus_ok",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=42, color="rgba(140,140,180,0.14)"),
        textangle=-30,
    )

    return fig

PRIMARY_COLOR = "#40c0ff"

plot_style = {
    "plot_bgcolor": "#0f0f1a",
    "paper_bgcolor": "#05050f",
    "font": dict(color="#e0e0ff", family=mtaurus_style.PLOTLY_FONT_FAMILY, size=16),
    "template": "plotly_dark",
}


def build_inflation_adjusted_figure(ticker: str, start_year: int | None, source: str = "yfinance",
                                    line_width: float = 1.12):
    df = compute_inflation_adjusted_df(ticker, start_year, source)
    if df is None or df.empty:
        return None
    return build_plotly_figure(df, ticker, line_width)
from returns_evolution_plot import run_intraday_evolution
# ---- Evolución de retornos ----
# ---- Evolución de retornos ----
# ---- Evolución de retornos ----
# ---- Evolución de retornos ----
if tool == "Evolución de retornos":
    groups = load_ticker_groups()
    group_names = ["(ninguno)"] + [g["name"] for g in groups]
    selected_group = st.selectbox("Grupo predefinido (tickergroups.json)", group_names)
    
    tickers_str = st.text_input("Tickers manuales (coma)", "")
    period = st.selectbox("Período", ["YTD", "MTD", "WTD", "1Y", "2Y", "5Y"])
    
    # === NEW: Custom start date ===
    use_custom_start = st.checkbox("Usar fecha de inicio personalizada", value=False)
    custom_start_date = None
    if use_custom_start:
        custom_start_date = st.date_input(
            "Fecha de inicio (baseline para retornos)",
            value=datetime.now() - timedelta(days=365),
            min_value=datetime(1900, 1, 1).date(),
            max_value=datetime.now().date()
        )
    
    compare_on = st.checkbox(
        "Comparar con una segunda fecha de inicio", value=False,
        help="Dibuja dos paneles con los mismos activos y colores, cada uno rebaseado a 0 en su propia fecha de inicio."
    )
    compare_start_date = None
    compare_layout = "vertical"
    if compare_on:
        compare_start_date = st.date_input(
            "Segunda fecha de inicio",
            value=datetime.now() - timedelta(days=90),
            min_value=datetime(1900, 1, 1).date(),
            max_value=datetime.now().date(),
            key="compare_start"
        )
        compare_layout = "horizontal" if st.radio(
            "Disposición", ["Uno arriba del otro", "Lado a lado"], horizontal=True
        ) == "Lado a lado" else "vertical"

    frequency_option = st.selectbox(
        "Frecuencia de retornos",
        ["Diaria", "Semanal", "Mensual"],
        index=0
    )
    freq_map = {"Diaria": "D", "Semanal": "W", "Mensual": "M"}
    
    group_name = st.text_input("Nombre del grupo (si manual)", "Activos")
    custom_title = st.text_input("Título personalizado (opcional)", "")
    max_lines = st.slider("Máx. líneas", 5, 40, 20)
    
    col1, col2 = st.columns(2)
    with col1:
        smooth = st.checkbox("Suavizar curvas", True)
    with col2:
        adjust_ccl = st.checkbox("Ajustar por USD CCL (YPFD.BA/YPF)", False)
       
    exclude = st.text_input("Excluir tickers (coma)", "")
    extended_hours = st.checkbox(
        "Usar Pre/After Market en el último dato (solo EEUU)", False,
        help="El último punto usa el último precio de 1 min incluyendo pre y after market, en vez del cierre regular."
    )

    with st.expander("Destacar puntos clave"):
        highlight_str = st.text_input(
            "Destacar tickers (coma)", "",
            help="Esos tickers se dibujan más gruesos y el resto se atenúa."
        )
        mark_extremes = st.checkbox(
            "Marcar pico, mínimo y último dato de los tickers destacados", False,
            help="Anota el máximo y el mínimo del período y cuántos puntos porcentuales está del pico."
        )
        rank_strips = st.checkbox(
            "Mostrar franjas de ranking (quién lideraba / quién iba último)", False,
            help="Dos franjas bajo el gráfico con el color del ticker que ocupaba el 1° y el último puesto cada día."
        )
        events_str = st.text_area(
            "Eventos (uno por línea: AAAA-MM-DD|texto)", "",
            help="Ejemplo: 2026-04-09|Aranceles. Dibuja una línea vertical con la etiqueta."
        )
    
    if st.button("Generar gráfico"):
        tickers = []
        final_group_name = group_name
        
        if selected_group != "(ninguno)":
            g = next(g for g in groups if g["name"] == selected_group)
            tickers = g["tickers"]
            final_group_name = g["name"]
        if tickers_str.strip():
            manual_tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
            tickers.extend(manual_tickers)
            if selected_group != "(ninguno)":
                final_group_name = f"{final_group_name} + manual"
        tickers = list(dict.fromkeys(tickers))
        
        if not tickers:
            st.warning("Elegí un grupo o ingresá al menos un ticker.")
        else:
            path = run_returns_evolution(
                tickers,
                period=period,
                group_name=final_group_name,
                custom_title=custom_title or None,
                max_lines=max_lines,
                exclude_tickers=exclude or None,
                smooth=smooth,
                ccl_adjust=adjust_ccl,
                frequency=freq_map[frequency_option],
                custom_start_date=custom_start_date,  # ← New parameter
                extended_hours=extended_hours,
                highlight=[t.strip().upper() for t in highlight_str.split(",") if t.strip()] or None,
                mark_extremes=mark_extremes,
                rank_strips=rank_strips,
                events=[l.strip() for l in events_str.splitlines() if l.strip()] or None,
                compare_start_date=compare_start_date,
                compare_layout=compare_layout,
            )
            if path:
                show_chart(path)
            else:
                st.warning("No se pudo generar el gráfico.")
elif tool == "Intradía":
    groups = load_ticker_groups()
    group_names = ["(ninguno)"] + [g["name"] for g in groups]
    selected_group = st.selectbox("Grupo predefinido (tickergroups.json)", group_names)
    
    tickers_str = st.text_input("Tickers manuales (coma)", "")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        selected_date = st.date_input(
            "Fecha del gráfico intradía",
            value=datetime.now().date(),
            min_value=(datetime.now() - timedelta(days=30)).date(),
            max_value=datetime.now().date()
        )
    with col2:
        baseline = st.radio(
            "Baseline",
            ["Apertura del día", "Cierre anterior", "Apertura de la ventana de tiempo"],
            horizontal=True
        )
    
    group_name = st.text_input("Nombre del grupo (si manual)", "Activos")
    custom_title = st.text_input("Título personalizado (opcional)", "")
    max_lines = st.slider("Máx. líneas", 5, 30, 15)
    smooth = st.checkbox("Suavizar curvas", True)
    prepost = st.checkbox("Incluir Pre-Market y After-Hours", False)

    # === NEW: ventana horaria opcional para recortar lo que se muestra ===
    if baseline == "Apertura de la ventana de tiempo":
        st.caption("Con este baseline, definí abajo la ventana horaria: la variación se calcula desde el primer dato de cada ticker dentro de ese rango.")
        limit_time_window = True
    else:
        limit_time_window = st.checkbox("Restringir horario mostrado en el gráfico", False)
    start_time_val = None
    end_time_val = None
    if limit_time_window:
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            start_time_val = st.time_input("Desde", value=datetime.strptime("09:30", "%H:%M").time())
        with tcol2:
            end_time_val = st.time_input("Hasta", value=datetime.strptime("16:00", "%H:%M").time())

    # === NEW: líneas verticales de referencia (sutiles, opcionales) ===
    ref_times_str = st.text_input(
        "Líneas de referencia (opcional, HH:MM o HH:MM|Etiqueta, separadas por coma)",
        "",
        help="Ej: 09:30|Apertura, 14:00|FOMC, 15:45"
    )

    if st.button("Generar gráfico intradía"):
        tickers = []
        final_group_name = group_name
        
        if selected_group != "(ninguno)":
            g = next(g for g in groups if g["name"] == selected_group)
            tickers = g["tickers"]
            final_group_name = g["name"]
        
        if tickers_str.strip():
            manual = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
            tickers.extend(manual)
            if selected_group != "(ninguno)":
                final_group_name = f"{final_group_name} + manual"
        
        tickers = list(dict.fromkeys(tickers))
        
        ref_times = None
        if ref_times_str.strip():
            ref_times = []
            for chunk in ref_times_str.split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                ref_times.append(chunk)  # el parseo de "HH:MM|Etiqueta" se hace en returns_evolution_plot

        if not tickers:
            st.warning("Elegí un grupo o ingresá al menos un ticker.")
        else:
            path = run_intraday_evolution(
                tickers,
                group_name=final_group_name,
                custom_title=custom_title or None,
                max_lines=max_lines,
                smooth=smooth,
                baseline=(
                    "open" if baseline == "Apertura del día"
                    else "close" if baseline == "Cierre anterior"
                    else "window"
                ),
                target_date=selected_date,        # ← NEW
                start_time=start_time_val,        # ← NEW
                end_time=end_time_val,             # ← NEW
                ref_times=ref_times,               # ← NEW
                prepost=prepost
            )
            if path and os.path.exists(path):
                show_chart(path)
            else:
                st.warning("No se pudieron obtener datos para esa fecha (yfinance solo guarda ~7 días de 1m). Prueba con una fecha más reciente.")
# ---- Top ruedas ----
elif tool == "Top ruedas":
    top_ratio = st.radio("Instrumento", ["Un solo ticker", "Ratio entre dos tickers (A/B)"], horizontal=True).startswith("Ratio")
    top_ticker2, top_factor = None, 1.0
    if top_ratio:
        rc1, rc2, rc3 = st.columns([2, 2, 1])
        top_ticker = rc1.text_input("Ticker A (numerador)", "YPFD.BA")
        top_ticker2 = rc2.text_input("Ticker B (denominador)", "YPF")
        top_factor = rc3.number_input("Multiplicador", min_value=0.0001, value=1.0, step=1.0, format="%.4f",
                                      help="Ajuste del ratio, p. ej. la cantidad de acciones por ADR. "
                                           "Con YPFD.BA/YPF ×1 da el CCL implícito.")
        st.caption("Solo se usan las ruedas en que hay datos de ambos instrumentos; 'vs rueda anterior' "
                   "significa vs la rueda anterior en común.")
    else:
        top_ticker = st.text_input("Ticker", "SPY")
    _keys = [k for k in TOP_METRICS if k.startswith("ratio_") == top_ratio]
    top_metric = st.selectbox(
        "Métrica",
        _keys,
        format_func=lambda k: TOP_METRICS[k][0],
    )
    top_basis = "hlc3"
    if top_metric == "volumen_nominal":
        top_basis = st.selectbox(
            "Precio para el volumen en dinero", ["hlc3", "ohlc4", "close"],
            format_func=lambda k: {"hlc3": "Típico (H+L+C)/3 × volumen", "ohlc4": "(O+H+L+C)/4 × volumen",
                                   "close": "Cierre × volumen"}[k],
            help="Con datos diarios el VWAP exacto no se puede calcular; esto es una aproximación. "
                 "El cierre × volumen es la más sesgada.")
    top_signed = TOP_METRICS[top_metric][1]
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        top_n = st.slider("Top N", 3, 30, 10)
    with tcol2:
        top_period = st.selectbox("Período", TOP_PERIODS, index=TOP_PERIODS.index("1Y"))
    top_mode = "abs"
    if top_signed:
        _modos = {"Mayor magnitud (sube o baja)": "abs", "Mayores subas": "up", "Mayores bajas": "down"}
        top_mode = _modos[st.radio("Orden", list(_modos.keys()), horizontal=True)]
    top_freq_lbl = st.radio("Frecuencia", ["Diaria (ruedas)", "Semanal (semanas)"], horizontal=True)
    top_freq = "W" if top_freq_lbl.startswith("Semanal") else "D"
    top_custom = st.checkbox("Usar rango de fechas personalizado", False)
    top_start = top_end = None
    if top_custom:
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            top_start = st.date_input("Desde", value=(datetime.now() - timedelta(days=365)).date(),
                                      min_value=datetime(1950, 1, 1).date(), max_value=datetime.now().date())
        with dcol2:
            top_end = st.date_input("Hasta", value=datetime.now().date(),
                                    min_value=datetime(1950, 1, 1).date(), max_value=datetime.now().date())
    top_hl = st.checkbox("Destacar con otro color las ruedas de un rango de fechas", False)
    top_hl_start = top_hl_end = None
    if top_hl:
        hcol1, hcol2 = st.columns(2)
        with hcol1:
            top_hl_start = st.date_input("Destacar desde", value=datetime(datetime.now().year, 1, 1).date(),
                                         min_value=datetime(1950, 1, 1).date(), max_value=datetime.now().date(),
                                         key="top_hl_start")
        with hcol2:
            top_hl_end = st.date_input("Destacar hasta", value=datetime.now().date(),
                                       min_value=datetime(1950, 1, 1).date(), max_value=datetime.now().date(),
                                       key="top_hl_end")
    top_color = st.radio(
        "Código de colores", ["Verde = suba · Rojo = baja", "Rojo = suba · Verde = baja (invertido)"], horizontal=True,
        help="El invertido sirve cuando una suba es 'mala', por ejemplo el CCL implícito o un ratio de tipo de cambio.")
    top_invert = top_color.startswith("Rojo")
    xcol1, xcol2 = st.columns(2)
    with xcol1:
        top_fwd = st.number_input(
            "Mostrar retorno de los N períodos siguientes (0 = no)", min_value=0, max_value=60, value=0, step=1,
            help="Agrega una columna con el retorno del cierre de la rueda al cierre N ruedas después "
                 "(1 = la rueda siguiente). Queda en '–' si todavía no pasaron N ruedas.")
    with xcol2:
        top_grad = st.checkbox("Degradé por antigüedad", False,
                               help="Las ruedas más recientes con el color más intenso y las más antiguas más tenues.")
    ocol1, ocol2 = st.columns(2)
    with ocol1:
        top_partial = st.checkbox("Incluir la rueda en curso (datos parciales)", False)
    with ocol2:
        top_by_date = st.checkbox("Ordenar por fecha (en vez de por valor)", False)

    if st.button("Generar gráfico"):
        if not top_ticker.strip() or (top_ratio and not (top_ticker2 or "").strip()):
            st.warning("Ingresá los dos tickers." if top_ratio else "Ingresá un ticker.")
        else:
            path, table = run_top_days(
                top_ticker, metric=top_metric, n=top_n, mode=top_mode, period=top_period,
                start_date=top_start, end_date=top_end, include_partial=top_partial,
                return_table=True, sort_by_date=top_by_date,
                highlight_start=top_hl_start, highlight_end=top_hl_end,
                fwd_sessions=int(top_fwd), recency_gradient=top_grad,
                frequency=top_freq,
                ticker2=top_ticker2, factor=top_factor,
                invert_colors=top_invert,
                price_basis=top_basis,
            )
            if path and os.path.exists(path):
                show_chart(path)
                with st.expander("Ver tabla"):
                    st.dataframe(table)
            else:
                st.warning("No se pudo generar el gráfico (sin datos para ese ticker/métrica/rango).")

# ---- Performance ----
# ---- Performance ----
elif tool == "Comparación interanual":
    from seasonal_plot import run_seasonal
    st.caption("El mismo activo, un año por línea: cada año arranca en 0 en la misma fecha del calendario.")
    sc_ratio = st.radio("Instrumento", ["Un solo ticker", "Ratio entre dos tickers (A/B)"], horizontal=True).startswith("Ratio")
    sc_t2, sc_factor = None, 1.0
    if sc_ratio:
        c1, c2, c3 = st.columns([2, 2, 1])
        sc_t1 = c1.text_input("Ticker A (numerador)", "YPFD.BA", key="sc_t1")
        sc_t2 = c2.text_input("Ticker B (denominador)", "YPF", key="sc_t2")
        sc_factor = c3.number_input("Multiplicador", min_value=0.0001, value=1.0, step=1.0, format="%.4f", key="sc_f")
    else:
        sc_t1 = st.text_input("Ticker", "SPY", key="sc_t1")
    c1, c2, c3 = st.columns(3)
    sc_start = c1.text_input("Desde (DD/MM)", "01/01", help="Fecha del calendario en que arranca cada año, p. ej. 01/01 o 01/09.")
    sc_end = c2.text_input("Hasta (DD/MM)", "31/12", help="Si es anterior al inicio, la ventana cruza el fin de año (01/09 a 31/03).")
    sc_n = c3.number_input("Cantidad de años", min_value=2, max_value=100, value=5, step=1)
    sc_years_str = st.text_input("Años específicos (opcional, separados por coma)", "",
                                 help="Si completás esto, se ignora la cantidad de años. Ej.: 2018, 2020, 2022, 2026")
    sc_hl_str = st.text_input("Año a destacar (opcional)", "",
                              help="Vacío: se destaca el año en curso. Si el año elegido no está entre los graficados, se agrega.")
    sc_mean = st.checkbox("Mostrar promedio de los años completos", True)
    sc_ghost = st.checkbox("Atenuar los demás años (modo fantasma)", False)
    sc_out, sc_alpha, sc_halo = 0, 0.22, False
    if sc_ghost:
        sc_alpha = st.slider("Intensidad de las líneas grises", 0.05, 0.80, 0.10 if sc_n >= 50 else 0.22, 0.01)
        sc_halo = st.checkbox("Halo suave en las líneas grises", False)
        sc_out = st.number_input("Años a semidestacar (los más alejados del promedio)", min_value=0, max_value=10,
                                 value=2, step=1, help="Según la distancia media a la curva promedio en todo el período.")
    if st.button("Generar gráfico", key="sc_go"):
        try:
            yrs = [int(x) for x in sc_years_str.replace(";", ",").split(",") if x.strip()] or None
            sc_hl = int(sc_hl_str) if sc_hl_str.strip() else None
            if sc_hl and not 1900 <= sc_hl <= 2100:
                raise ValueError
            p = run_seasonal(sc_t1, sc_start, sc_end, int(sc_n),
                             ticker2=sc_t2, factor=sc_factor, show_mean=sc_mean, years=yrs, highlight=sc_hl,
                             ghost=sc_ghost, n_outliers=int(sc_out),
                             ghost_alpha=sc_alpha, ghost_halo=sc_halo)
        except ValueError:
            p = None
            st.warning("Revisá el formato de las fechas (DD/MM) y de los años.")
        if p:
            show_chart(p)
        else:
            st.warning("No se pudo generar el gráfico (¿ticker sin datos en esas fechas?).")
elif tool == "Performance":
    QUICK_PAIR_OPTIONS = ["YTD vs MTD", "YTD vs WTD", "MTD vs WTD", "1Y vs YTD", "2Y vs 1Y", "5Y vs 1Y"]
    groups = load_ticker_groups()
    group_names = ["(ninguno)"] + [g["name"] for g in groups]
    selected_group = st.selectbox("Grupo predefinido (tickergroups.json)", group_names)

    fuente_label = st.radio(
        "Datos", ["Yahoo Finance", "BYMA (Data912): acciones locales y bonos"], horizontal=True,
        help="Con BYMA se usan los tickers locales (GGAL o GGAL.BA, AL30, AL30D).",
    )
    perf_source = "byma" if fuente_label.startswith("BYMA") else "yahoo"
    total_return = True
    if perf_source == "byma":
        total_return = st.radio("Retorno", ["Total (con dividendos/cupones)", "Solo precio"],
                                horizontal=True).startswith("Total")

    moneda_label = st.selectbox(
        "Moneda",
        ["Nominal (moneda de origen)", "Dólares (CCL)", "Pesos constantes (IPC)",
         "Comparar: dólares CCL vs pesos constantes"],
        help="Los tickers sin .BA de Yahoo se toman como dólares.",
    )
    currency = {"Nom": "nominal", "Dól": "usd", "Pes": "real", "Com": "usd_vs_real"}[moneda_label[:3]]
    compare_currency = currency == "usd_vs_real"
    
    tickers_str = st.text_input("Tickers manuales (coma)", "")
    
    period = st.selectbox("Período", ["YTD", "1Y", "2Y", "5Y", "MTD", "WTD"])
    
    # === NEW: Custom start date ===
    use_custom_start = st.checkbox("Usar fecha de inicio personalizada", value=False)
    custom_start_date = None
    custom_start_date_2 = None
    label_a = label_b = None
    sort_by = "A"
    dual_style = "auto"
    if use_custom_start:
        custom_start_date = st.date_input(
            "Fecha de inicio (baseline para performance)",
            value=datetime.now() - timedelta(days=365),
            min_value=datetime(1900, 1, 1).date(),
            max_value=datetime.now().date()
        )

        compare_two = not compare_currency and st.checkbox(
            "Comparar con una segunda fecha de inicio",
            value=False,
            help="Muestra en el mismo gráfico la performance desde dos fechas de inicio distintas.",
        )
        if compare_two:
            custom_start_date_2 = st.date_input(
                "Segunda fecha de inicio",
                value=min(datetime.now().date(), custom_start_date + timedelta(days=3)),
                min_value=datetime(1900, 1, 1).date(),
                max_value=datetime.now().date(),
            )
            col_a, col_b = st.columns(2)
            label_a = col_a.text_input(
                "Nombre de la 1.ª fecha (opcional)", "",
                placeholder="Ej.: Cierre del viernes previo a la 1.ª vuelta",
            )
            label_b = col_b.text_input(
                "Nombre de la 2.ª fecha (opcional)", "",
                placeholder="Ej.: Cierre del lunes posterior a la 1.ª vuelta",
            )

    # Comparación rápida: dos períodos predefinidos, sin elegir fechas a mano
    quick_pair = None
    if not use_custom_start and not compare_currency:
        quick_label = st.selectbox(
            "Comparación rápida (2 períodos)",
            ["Ninguna"] + QUICK_PAIR_OPTIONS,
            help="Compara dos períodos en el mismo gráfico sin elegir fechas. "
                 "Si elegís una combinación, se ignora el selector «Período».",
        )
        if quick_label != "Ninguna":
            quick_pair = tuple(quick_label.split(" vs "))

    if custom_start_date_2 is not None or quick_pair or compare_currency:
        by_date = custom_start_date_2 is not None
        sort_label = st.radio("Ordenar por", ["Dólares", "Pesos constantes"] if compare_currency else
                              ["1.ª fecha", "2.ª fecha"] if by_date else ["1.º período", "2.º período"],
                              horizontal=True)
        sort_by = "A" if sort_label.startswith(("1", "Dól")) else "B"
        style_label = st.selectbox(
            "Estilo (2 fechas)",
            ["Automático", "Barras pareadas", "Barra ancha + barra fina"],
            help="Automático: barras pareadas hasta ~24 tickers; con más, barra ancha (1.ª serie) "
                 "+ barra fina (2.ª serie). Con dos series el gráfico siempre es horizontal.",
        )
        dual_style = {"Automático": "auto", "Barras pareadas": "paired",
                      "Barra ancha + barra fina": "bullet"}[style_label]

    orientation_label = st.selectbox(
        "Orientación",
        ["Automática", "Horizontal", "Vertical"],
        help="Automática: horizontal hasta ~35 barras (más legible, formato más alto), vertical con más.",
    )
    orientation = {"Automática": "auto", "Horizontal": "horizontal", "Vertical": "vertical"}[orientation_label]

    col_two, col_sym = st.columns(2)
    two_columns = col_two.checkbox(
        "Dos columnas (perdedores | ganadores)", False,
        help="Perdedores a la izquierda y ganadores a la derecha, con la misma escala; el eje del cero se corre "
             "según los extremos de cada lado. Solo con orientación Automática u Horizontal y una sola fecha de inicio.",
    )
    symlog = col_sym.checkbox(
        "Escala symlog (comprime extremos)", False,
        help="Escala lineal para el grueso de las barras y logarítmica para los extremos: un outlier no aplasta "
             "al resto. Solo con una sola fecha de inicio.",
    )

    show_descriptions = st.checkbox(
        "Mostrar descripciones junto al ticker", True,
        help="Muestra, por ejemplo, 'XLK (Tecnología)' en lugar de 'XLK' (descripciones de config/ticker_groups.json). "
             "Desactivalo si las etiquetas quedan muy largas.",
    )

    col_br, col_top = st.columns(2)
    show_breadth = col_br.checkbox(
        "Línea de amplitud en el subtítulo", False,
        help="Agrega 'X de N en baja · Y en suba', calculado con todos los activos. Solo con una sola fecha de inicio.",
    )
    max_bars_side = col_top.number_input(
        "Máx. barras por lado (0 = todas)", min_value=0, value=0, step=5,
        help="Muestra solo las N mayores subas y las N mayores bajas. Se aclara en el subtítulo. "
             "Solo con una sola fecha de inicio.",
    )

    subtitle = st.text_area(
        "Subtítulo / aclaración (opcional)",
        "",
        height=80,
        placeholder="Ej.: Datos desde el cierre del lunes posterior a la primera vuelta",
        help="Se muestra bajo la línea del período. Se ajusta solo al ancho del gráfico.",
    )

    if st.button("Generar gráfico"):
        tickers = []
        group_name = "Activos"
        
        if selected_group != "(ninguno)":
            g = next(g for g in groups if g["name"] == selected_group)
            tickers = g["tickers"]
            group_name = g["name"]
        
        if tickers_str.strip():
            manual = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
            tickers.extend(manual)
            if selected_group == "(ninguno)":
                group_name = "Custom"
            else:
                group_name = f"{group_name} + manual"
        
        if not tickers:
            st.warning("Elegí un grupo o ingresá al menos un ticker.")
        elif custom_start_date_2 is not None and custom_start_date_2 == custom_start_date:
            st.warning("Las dos fechas de inicio son iguales: elegí fechas distintas.")
        else:
            # Si performance_plot.py desplegado es una versión anterior a este app.py, avisar en claro
            # (en vez de un TypeError) y no dibujar: un gráfico sin la 2.ª fecha podría publicarse por error.
            import inspect
            _needed = ["orientation", "subtitle", "custom_start_date_2", "label_a", "label_b", "sort_by", "dual_style", "compare_periods", "two_columns", "symlog", "top_n", "show_breadth", "source", "currency", "total_return", "avisos"]
            _missing = [k for k in _needed if k not in inspect.signature(run_performance).parameters]
            if _missing:
                st.error(
                    "El performance_plot.py desplegado es una versión anterior a este app.py: no acepta "
                    + ", ".join(_missing) + ". Subí la versión nueva de performance_plot.py "
                    "(junto con mtaurus_style.py) y reiniciá la app."
                )
                st.stop()
            avisos = []
            path = run_performance(
                tickers,
                period=period,
                group_name=group_name,
                tickers_file=TICKERGROUPSFILE if show_descriptions else None,
                source=perf_source,
                currency=currency,
                total_return=total_return,
                avisos=avisos,
                custom_start_date=custom_start_date,  # ← NEW
                orientation=orientation,
                subtitle=subtitle.strip() or None,
                custom_start_date_2=custom_start_date_2,
                label_a=(label_a or "").strip() or None,
                label_b=(label_b or "").strip() or None,
                sort_by=sort_by,
                dual_style=dual_style,
                compare_periods=quick_pair,
                two_columns=two_columns,
                symlog=symlog,
                top_n=int(max_bars_side) or None,
                show_breadth=show_breadth
            )
            for aviso in avisos:
                st.warning(aviso)
            if path and os.path.exists(path):
                show_chart(path)
            else:
                st.warning("No se pudo generar el gráfico de performance.")


# ---- Drawdown ----
elif tool == "Drawdown":
    ticker = st.text_input("Ticker", "SPY")
    start_year = st.number_input("Año de inicio (opcional)", min_value=1900, max_value=2100, value=2000)
    from_last_ath = st.checkbox("Desde último ATH", False)

    if st.button("Generar gráfico"):
        path = run_drawdown(ticker, start_year=start_year, from_last_ath=from_last_ath)
        if path:
            show_chart(path)
        else:
            st.warning("No se pudo generar el gráfico.")

# ---- Correlación ----
elif tool == "Correlación":
    groups = load_correlation_groups()
    group_titles = [g["title"] for g in groups]

    selected_groups = st.multiselect(
        "Grupos predefinidos (correlationgroups.json)", group_titles,
        help="Podés elegir más de uno: se combinan en una sola matriz (sin tickers repetidos).",
    )
    tickers_str = st.text_input("Tickers manuales (coma)", "")
    custom_title = st.text_input("Título (opcional)", "")
    corr_start = st.number_input(
        "Año de inicio (0 = últimos 5 años)", min_value=0, max_value=datetime.now().year - 1, value=0, step=1,
        help="Desde qué año se calculan las correlaciones (desde el 1 de enero de ese año). Probar con ventanas "
             "distintas (por ejemplo 1, 3 y 5 años) sirve para ver qué grupos se mantienen estables.",
    )
    corr_blocks = st.slider(
        "Bloques marcados con líneas gruesas (0 = automático)",
        min_value=0, max_value=20, value=0,
        help="Más bloques = grupos más chicos. Solo aplica con más de 12 tickers (cuando se ordenan por similitud).",
    )
    corr_subblocks = st.slider(
        "Subbloques marcados con líneas finas (0 = sin subbloques)",
        min_value=0, max_value=40, value=0,
        help="Segundo nivel, más fino. Tiene que ser mayor que la cantidad de bloques; si no, se ignora.",
    )
    corr_residual = st.checkbox(
        "Agrupar sin el factor de mercado (residual)", value=False,
        help="Los grupos se calculan quitando el componente común a casi todos los activos, para que se vea la estructura interna. La matriz sigue mostrando la correlación original.",
    )
    corr_dendro = st.checkbox(
        "Generar también el dendrograma", value=False,
        help="Imagen aparte con el árbol del agrupamiento jerárquico.",
    )
    with st.expander("Opciones avanzadas", expanded=False):
        corr_inverse_txt = st.text_input(
            "Inversos / volatilidad que se agrupan aparte (coma)", "VXX, SH, PSQ",
            help="Solo se usa con 'Agrupar sin el factor de mercado'. Esos tickers se excluyen del cálculo del "
                 "factor común y forman su propio bloque. Vacío = ninguno.",
        )
        corr_min_block = st.slider(
            "Tamaño mínimo de un bloque", 1, 5, 2,
            help="Los bloques con menos tickers que esto se fusionan con el bloque vecino más parecido. "
                 "1 = no fusionar (los activos raros quedan aislados).",
        )
        corr_csv = st.checkbox(
            "Generar también la tabla de grupos (CSV)", value=False,
            help="Archivo descargable con el bloque y subbloque de cada ticker y la correlación promedio dentro "
                 "de cada bloque.",
        )

    if st.button("Generar matriz"):
        tickers = []
        title = custom_title or "Acciones"

        if selected_groups:
            chosen = [g for g in groups if g["title"] in selected_groups]
            tickers = list(dict.fromkeys(t.upper() for g in chosen for t in g["tickers"]))
            if not custom_title:
                title = " + ".join(g["title"] for g in chosen)

        if tickers_str.strip():
            tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
            if not custom_title and not selected_groups:
                title = "Custom"

        if not tickers:
            st.warning("Elegí un grupo o ingresá al menos un ticker.")
        else:
            for _f in (DENDROGRAM_FILE, CLUSTERS_CSV_FILE):
                if os.path.exists(_f):
                    os.remove(_f)  # evita mostrar archivos viejos si esta corrida falla
            inverse = [t.strip().upper() for t in corr_inverse_txt.replace(";", ",").split(",") if t.strip()]
            path = run_correlation(
                tickers, title=title, start_year=(int(corr_start) or None),
                n_blocks=corr_blocks, n_subblocks=corr_subblocks,
                residual=corr_residual, dendrogram=corr_dendro, csv=corr_csv,
                inverse=inverse, min_block_size=corr_min_block,
            )
            if path:
                show_chart(path)
                if corr_dendro and os.path.exists(DENDROGRAM_FILE):
                    show_chart(os.path.abspath(DENDROGRAM_FILE))
                if corr_csv and os.path.exists(CLUSTERS_CSV_FILE):
                    with open(CLUSTERS_CSV_FILE, "rb") as _fh:
                        _csv_bytes = _fh.read()
                    try:
                        st.download_button("Descargar tabla de grupos (CSV)", _csv_bytes,
                                           file_name="grupos_correlacion.csv", mime="text/csv", on_click="ignore")
                    except Exception:  # versiones de Streamlit sin on_click="ignore"
                        st.download_button("Descargar tabla de grupos (CSV)", _csv_bytes,
                                           file_name="grupos_correlacion.csv", mime="text/csv")
            else:
                st.warning("No se pudo generar la matriz.")


# ---- Formación de cartera ----
elif tool == "Formación de cartera":
    render_portfolio_ui(load_correlation_groups())


# ---- Heatmap histórico ----
elif tool == "Heatmap histórico":
    ticker = st.text_input("Ticker", "SPY")
    start_year = st.number_input("Año de inicio (opcional)", min_value=1900, max_value=2100, value=1990)
    source = st.selectbox("Fuente de datos", FUENTES_DATOS, index=0)

    col1, col2 = st.columns(2)
    with col1:
        second_ticker = st.text_input("Segundo ticker (ratio, opcional)", "")
    with col2:
        third_ticker = st.text_input("Tercer ticker (ratio, opcional)", "")
    apply_ccl = st.checkbox(
        "Dolarizar por CCL (YPFD.BA/YPF con histórico BCRA para ^MERV, o GD30/GD30C en otras fuentes)",
        False,
    )

    if st.button("Generar heatmap"):
        path = run_heatmap(
            ticker,
            start_year=int(start_year) if start_year else None,
            source=source,
            second_ticker=second_ticker.strip().upper() or None,
            third_ticker=third_ticker.strip().upper() or None,
            apply_ccl=apply_ccl,
        )
        if path:
            show_chart(path)
        else:
            st.warning("No se pudo generar el gráfico.")

# ---- Distribución (Histograma / Ranking / Rachas) ----
elif tool == "Distribución (Histograma / Ranking / Rachas)":
    ticker = st.text_input("Ticker", "GGAL.BA")
    start_year = st.number_input("Año de inicio (opcional)", min_value=1900, max_value=2100, value=2015)
    source = st.selectbox("Fuente de datos", FUENTES_DATOS, index=0)
    analysis_period = st.radio("Período de análisis", ["Mes a Mes", "Trimestre a Trimestre"], horizontal=True)
    metric = st.radio("Métrica para el gráfico de cambios típicos", ["Promedio", "Mediana"], horizontal=True)

    col1, col2 = st.columns(2)
    with col1:
        second_ticker = st.text_input("Segundo ticker (ratio, opcional)", "")
    with col2:
        third_ticker = st.text_input("Tercer ticker (ratio, opcional)", "")
    apply_ccl = st.checkbox("Dolarizar por CCL", False)

    if st.button("Analizar distribución"):
        freq_label = "Mensual" if analysis_period == "Mes a Mes" else "Trimestral"
        kwargs = dict(
            start_year=int(start_year) if start_year else None,
            source=source,
            second_ticker=second_ticker.strip().upper() or None,
            third_ticker=third_ticker.strip().upper() or None,
            apply_ccl=apply_ccl,
        )

        # 1) Línea de tiempo de variaciones por período
        line_path = run_period_line(ticker, analysis_period=analysis_period, **kwargs)
        if line_path:
            show_chart(line_path)

        # 2) Histograma + gaussiana
        hist_path = run_histogram(ticker, frequency=freq_label, **kwargs)
        if hist_path:
            show_chart(hist_path)
        else:
            st.warning("No se pudo generar el histograma.")

        # 3) Cambios típicos (promedio o mediana) por mes/trimestre
        avg_path = run_average_changes(ticker, analysis_period=analysis_period, metric=metric, **kwargs)
        if avg_path:
            show_chart(avg_path)

        # 4) Ranking mensual/trimestral (+ total de años, embebido)
        rank_path = run_period_ranking(ticker, analysis_period=analysis_period, **kwargs)
        if rank_path:
            show_chart(rank_path)
        else:
            st.warning("No se pudo generar el ranking.")

        # 5) Ranking anual, separado (cantidad de meses/trimestres +/- por año)
        yearly_rank_path = run_yearly_ranking(ticker, analysis_period=analysis_period, **kwargs)
        if yearly_rank_path:
            show_chart(yearly_rank_path)

        # 6) Estadísticas descriptivas
        stats = run_descriptive_stats(ticker, analysis_period=analysis_period, **kwargs)
        if stats:
            st.markdown("**Estadísticas descriptivas**")
            cols = st.columns(len(stats))
            for col, (label, value) in zip(cols, stats.items()):
                col.metric(label, value)

        # 7) Drawdown — reutiliza el módulo ya existente (mismo enfoque, sin duplicar)
        dd_path = run_drawdown(ticker, start_year=int(start_year) if start_year else None)
        if dd_path:
            show_chart(dd_path)

        # 8) Rachas (tabular)
        with st.expander("📊 Análisis de rachas"):
            streaks = run_streaks(ticker, analysis_period=analysis_period, **kwargs)
            if streaks:
                st.dataframe(pd.DataFrame(streaks))
            else:
                st.info("Datos insuficientes para detectar rachas.")

# ---- Precio ajustado por inflación ----
elif tool == "Precio ajustado por inflación":
    ticker = st.text_input("Ticker", "AAPL.BA")
    start_year = st.number_input(
        "Año de inicio (opcional)",
        min_value=1900,
        max_value=2100,
        value=2000,
    )
    source = st.selectbox("Fuente de datos", FUENTES_DATOS, index=0)
    line_width_infl = st.slider(
        "Grosor de la línea principal", min_value=0.5, max_value=5.0, value=1.5, step=0.5,
        key="data_line_width_infl",
    )

    if st.button("Generar gráfico"):
        fig = build_inflation_adjusted_figure(
            ticker.strip().upper(),
            int(start_year) if start_year else None,
            source=source,
            line_width=line_width_infl,
        )
        if fig is None:
            st.warning("No se pudo generar el gráfico (datos insuficientes o CPI vacío).")
        else:
            st.plotly_chart(fig, use_container_width=True)

        path_lineal, path_log = generate_matplotlib_plots(
            ticker.strip().upper(),
            start_year=int(start_year) if start_year else None,
            source=source,
            line_width=line_width_infl,
        )
        if path_lineal and path_log:
            st.markdown("**Versión Matplotlib (más liviana para celular):**")
            col1, col2 = st.columns(2)
            with col1:
                show_chart(path_lineal)
            with col2:
                show_chart(path_log)


# ---- Calculadora de Inflación Histórica ----
elif tool == "Calculadora de Inflación Histórica":
    st.subheader("Calculador de precios por inflación (Argentina)")

    st.markdown(
        """
Esta calculadora te dice cuánto valdría **hoy** una plata que tenías en el pasado
(o cuánto necesitabas en el pasado para comprar lo mismo que hoy).

**Dos efectos separados que hay que tener en cuenta:**
1. **Inflación**: con el tiempo, los precios suben y el dinero pierde poder de compra.
2. **Cambios de moneda**: además de la inflación, Argentina cambió de moneda varias
   veces y le "sacó ceros" a los billetes para simplificarlos:
   - Peso Moneda Nacional (hasta 1970)
   - Peso Ley 18.188 (1970 en adelante, se sacaron 2 ceros)
   - Peso Argentino (1983 en adelante, se sacaron 4 ceros)
   - Austral (1985 en adelante, se sacaron 3 ceros)
   - Peso (1992 en adelante, se sacaron 4 ceros — es la moneda actual)

   Por ejemplo: $10.000.000 de Pesos Moneda Nacional (antes de 1970) equivalen,
   **solo por los cambios de moneda** (sin contar la inflación), a $1 Peso actual.
        """
    )

    daily_cpi = data_sources.cargar_cpi("AR")
    ultima_fecha_real = data_sources.cpi_ultima_fecha_real("AR")
    hoy = pd.Timestamp(datetime.now().date())
    if ultima_fecha_real is not None and ultima_fecha_real < hoy.to_period("M").to_timestamp():
        st.caption(
            f"⚠️ IPC Argentina: último dato oficial publicado es de "
            f"{ultima_fecha_real.strftime('%B %Y')}. Los días posteriores usan una "
            f"estimación basada en el promedio de los últimos 3 meses."
        )

    if daily_cpi.empty:
        st.error("No se pudo cargar el IPC de Argentina (ni API en vivo, ni CSV remoto, ni snapshot local).")
    else:
        value_choice = st.radio(
            "¿Qué querés calcular?",
            ("Fecha de Inicio", "Fecha de Fin"),
            captions=[
                "Tengo un monto en el pasado y quiero saber cuánto vale hoy",
                "Tengo un monto de hoy y quiero saber cuánto necesitaba en el pasado",
            ],
            key="inflacion_calc_choice",
        )

        incluir_cambios_moneda = st.checkbox(
            "Tener en cuenta los cambios de moneda (además de la inflación)",
            value=True,
            help=(
                "Si lo dejás tildado, además del ajuste por inflación te muestro el "
                "equivalente en Pesos de hoy, aplicando también la quita de ceros de "
                "cada cambio de moneda. Si lo destildás, solo ves el ajuste por "
                "inflación, en la moneda de esa época."
            ),
            key="inflacion_calc_incluir_moneda",
        )

        st.caption(
            "⚠️ Estos cálculos son aproximados: usan el IPC mensual interpolado día a día. "
            "Cuanto más largo el período o más alta la inflación acumulada, menos exacto "
            "es el resultado en el día a día (aunque el número final es confiable)."
        )

        min_date = daily_cpi.index.min().date()
        max_date = daily_cpi.index.max().date()

        if value_choice == "Fecha de Inicio":
            start_date = st.date_input(
                "Selecciona la fecha de inicio:",
                min_value=min_date, max_value=max_date, value=min_date,
                key="inflacion_calc_start",
            )
            end_date = st.date_input(
                "Selecciona la fecha de fin:",
                min_value=min_date, max_value=max_date, value=max_date,
                key="inflacion_calc_end",
            )
            start_value = st.number_input(
                "Ingresa el monto que tenías en la fecha de inicio:",
                min_value=0.0, value=100.0, key="inflacion_calc_start_value",
            )

            start_dt = datetime.combine(start_date, datetime.min.time())
            moneda_inicio = data_sources.get_currency(start_dt)

            try:
                start_inflation = daily_cpi.loc[pd.to_datetime(start_date)]
                end_inflation = daily_cpi.loc[pd.to_datetime(end_date)]
                factor = end_inflation / start_inflation
                end_value_misma_moneda = start_value * factor

                start_fmt, _ = data_sources.format_arg_amount(start_value)
                end_fmt, end_fmt_sci = data_sources.format_arg_amount(end_value_misma_moneda)

                st.markdown("#### Resultado")
                st.write(f"**Monto original:** {moneda_inicio} {start_fmt} (al {start_date.strftime('%d/%m/%Y')})")
                st.caption(data_sources.amount_to_words(start_value, moneda_inicio))

                st.write(
                    f"**Ajustado solo por inflación**, en la misma moneda de esa época "
                    f"({moneda_inicio}): {moneda_inicio} {end_fmt}"
                    + (f" ({end_fmt_sci})" if end_fmt_sci else "")
                )
                st.caption(
                    f"Esto responde: ¿cuántos {moneda_inicio} necesitarías hoy, "
                    f"**en esa misma moneda vieja**, para tener el mismo poder de compra? "
                    "No tiene en cuenta que esa moneda ya no existe."
                )
                st.caption(data_sources.amount_to_words(end_value_misma_moneda, moneda_inicio))

                if incluir_cambios_moneda:
                    start_en_pesos_actuales = data_sources.to_current_peso(start_value, start_dt)
                    end_en_pesos_actuales = start_en_pesos_actuales * factor

                    pesos_ini_fmt, pesos_ini_sci = data_sources.format_arg_amount(start_en_pesos_actuales, 8)
                    pesos_fin_fmt, pesos_fin_sci = data_sources.format_arg_amount(end_en_pesos_actuales)

                    st.write("---")
                    st.write(
                        f"**Solo por el cambio de moneda** (sin inflación), esos "
                        f"{moneda_inicio} {start_fmt} equivalen hoy a: ARS {pesos_ini_fmt}"
                        + (f" ({pesos_ini_sci})" if pesos_ini_sci else "")
                    )
                    st.write(
                        f"**Resultado final (inflación + cambio de moneda), en Pesos actuales:** "
                        f"ARS {pesos_fin_fmt}" + (f" ({pesos_fin_sci})" if pesos_fin_sci else "")
                    )
                    st.caption(
                        "Este es el número más útil en la práctica: cuántos Pesos de hoy "
                        "necesitarías para tener el mismo poder de compra que tenías en la "
                        "fecha de inicio, contando todo (inflación y cambios de moneda)."
                    )
                    st.caption(data_sources.amount_to_words(end_en_pesos_actuales, "pesos"))
            except KeyError as e:
                st.error(f"Error al obtener la inflación para las fechas seleccionadas: {e}")

        else:
            start_date = st.date_input(
                "Selecciona la fecha de inicio:",
                min_value=min_date, max_value=max_date, value=min_date,
                key="inflacion_calc_start2",
            )
            end_date = st.date_input(
                "Selecciona la fecha de fin:",
                min_value=start_date, max_value=max_date, value=max_date,
                key="inflacion_calc_end2",
            )
            end_value = st.number_input(
                "Ingresa el monto que tenés en la fecha de fin:",
                min_value=0.0, value=100.0, key="inflacion_calc_end_value",
            )

            start_dt = datetime.combine(start_date, datetime.min.time())
            end_dt = datetime.combine(end_date, datetime.min.time())
            moneda_inicio = data_sources.get_currency(start_dt)
            moneda_fin = data_sources.get_currency(end_dt)

            try:
                start_inflation = daily_cpi.loc[pd.to_datetime(start_date)]
                end_inflation = daily_cpi.loc[pd.to_datetime(end_date)]
                factor = end_inflation / start_inflation
                start_value_misma_moneda = end_value / factor

                end_fmt, _ = data_sources.format_arg_amount(end_value)
                start_fmt, start_fmt_sci = data_sources.format_arg_amount(start_value_misma_moneda)

                st.markdown("#### Resultado")
                st.write(f"**Monto de referencia:** {moneda_fin} {end_fmt} (al {end_date.strftime('%d/%m/%Y')})")
                st.caption(data_sources.amount_to_words(end_value, moneda_fin))

                st.write(
                    f"**Deflactado solo por inflación**, en la misma moneda ({moneda_fin}): "
                    f"{moneda_fin} {start_fmt}" + (f" ({start_fmt_sci})" if start_fmt_sci else "")
                )
                st.caption(
                    f"Esto responde: ¿cuántos {moneda_fin} necesitabas en la fecha de "
                    "inicio para tener el mismo poder de compra? Sin tener en cuenta "
                    "que en esa época podía existir otra moneda."
                )
                st.caption(data_sources.amount_to_words(start_value_misma_moneda, moneda_fin))

                if incluir_cambios_moneda:
                    end_en_pesos_actuales = data_sources.to_current_peso(end_value, end_dt)
                    start_en_pesos_actuales = end_en_pesos_actuales / factor
                    start_moneda_historica = data_sources.from_current_peso(start_en_pesos_actuales, start_dt)

                    pesos_fin_fmt, pesos_fin_sci = data_sources.format_arg_amount(end_en_pesos_actuales)
                    hist_fmt, hist_sci = data_sources.format_arg_amount(start_moneda_historica, 8)

                    st.write("---")
                    st.write(
                        f"**Solo por el cambio de moneda**, ese monto equivale hoy a: "
                        f"ARS {pesos_fin_fmt}" + (f" ({pesos_fin_sci})" if pesos_fin_sci else "")
                    )
                    st.caption(data_sources.amount_to_words(end_en_pesos_actuales, "pesos"))

                    st.write(
                        f"**Resultado final, en la moneda que circulaba el "
                        f"{start_date.strftime('%d/%m/%Y')} ({moneda_inicio}):** "
                        f"{moneda_inicio} {hist_fmt}" + (f" ({hist_sci})" if hist_sci else "")
                    )
                    st.caption(
                        f"Esto te dice cuántos billetes de {moneda_inicio} necesitabas en "
                        "esa fecha para comprar lo mismo que hoy — contando inflación y "
                        "cambios de moneda."
                    )
                    st.caption(data_sources.amount_to_words(start_moneda_historica, moneda_inicio))
            except KeyError as e:
                st.error(f"Error al obtener la inflación para las fechas seleccionadas: {e}")


# ---- Ajustadora de Acciones por Inflación (Argentina) ----
elif tool == "Ajustadora de Acciones por Inflación (Argentina)":
    st.subheader("Ajustadora de acciones por inflación (Argentina)")
    source = st.selectbox("Fuente de datos", FUENTES_DATOS, index=0)

    tickers_input = st.text_input(
        "Ingresa los tickers separados por comas (ej: AAPL.BA, MSFT.BA, META):",
        key="tickers_input_arg",
    )
    sma_period = st.number_input("Períodos para el SMA del primer ticker:", min_value=1, value=10, key="sma_period_input_arg")

    daily_cpi_ar = data_sources.cargar_cpi("AR")
    if daily_cpi_ar.empty:
        st.error("No se pudo cargar el IPC de Argentina.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            plot_start_date = st.date_input(
                "Fecha de inicio del gráfico:",
                min_value=daily_cpi_ar.index.min().date(), max_value=daily_cpi_ar.index.max().date(),
                value=(daily_cpi_ar.index.max() - timedelta(days=365)).date(), key="plot_start_date_input_arg",
            )
        with col2:
            plot_end_date = st.date_input(
                "Fecha de fin del gráfico:",
                min_value=plot_start_date, max_value=daily_cpi_ar.index.max().date(),
                value=daily_cpi_ar.index.max().date(), key="plot_end_date_input_arg",
            )

        force_inflation_arg = st.checkbox("Aplicar ajuste por inflación a todos los tickers (incluyendo no-.BA)", False, key="force_inflation_arg")
        show_percentage = st.checkbox("Mostrar valores ajustados como porcentajes", False, key="show_percentage_arg")
        show_percentage_from_recent = st.checkbox("Porcentajes desde el valor más reciente", False, key="show_percentage_from_recent_arg")
        is_percentage_mode = show_percentage or show_percentage_from_recent
        use_log_scale_arg = st.checkbox("Escala logarítmica en el eje Y", False, key="use_log_scale_arg", disabled=is_percentage_mode) and not is_percentage_mode
        show_nominal_ghost_arg = st.checkbox("Incluir línea fantasma con el valor nominal", False, key="show_nominal_ghost_arg")

        if tickers_input:
            fig, fig_mpl, nominal_dict, adjusted_dict, ticker_var_map, errors = stock_adjuster.graficar_activos_ajustados(
                tickers_input=tickers_input, sma_period=sma_period, plot_start_date=plot_start_date,
                daily_cpi_serie=daily_cpi_ar, source=source, moneda="ARS", colors=COLORS,
                is_percentage_mode=is_percentage_mode, show_percentage_from_recent=show_percentage_from_recent,
                use_log_scale=use_log_scale_arg, show_nominal_ghost=show_nominal_ghost_arg,
                siempre_ajustar=False, force_inflation=force_inflation_arg, plot_end_date=plot_end_date,
                line_width=DATA_LINE_WIDTH, opciones=OPCIONES_PNG,
            )
            for err in errors:
                st.error(err)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Versión Matplotlib (más liviana para celular):**")
            st.pyplot(fig_mpl)
            # Guardado para que "Cálculos Personalizados" pueda usar estos mismos datos
            st.session_state['sa_nominal_ar'] = nominal_dict
            st.session_state['sa_var_map_ar'] = ticker_var_map

# ---- Ajustadora de Acciones por Inflación (EEUU) ----
elif tool == "Ajustadora de Acciones por Inflación (EEUU)":
    st.subheader("Ajustadora de acciones por inflación (EEUU)")
    source = st.selectbox("Fuente de datos", FUENTES_DATOS, index=0)

    tickers_input_us = st.text_input(
        "Ingresa los tickers separados por comas (ej: AAPL, MSFT, META.BA):",
        key="tickers_input_us",
    )
    sma_period_us = st.number_input("Períodos para el SMA del primer ticker:", min_value=1, value=10, key="sma_period_input_us")

    daily_us_cpi = data_sources.cargar_cpi("US")
    if daily_us_cpi.empty:
        st.error("No se pudo cargar el CPI de EE.UU.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            plot_start_date_us = st.date_input(
                "Fecha de inicio del gráfico:",
                min_value=daily_us_cpi.index.min().date(), max_value=daily_us_cpi.index.max().date(),
                value=(daily_us_cpi.index.max() - timedelta(days=365)).date(), key="plot_start_date_input_us",
            )
        with col2:
            plot_end_date_us = st.date_input(
                "Fecha de fin del gráfico:",
                min_value=plot_start_date_us, max_value=daily_us_cpi.index.max().date(),
                value=daily_us_cpi.index.max().date(), key="plot_end_date_input_us",
            )

        show_percentage_us = st.checkbox("Mostrar valores ajustados como porcentajes", False, key="show_percentage_us")
        show_percentage_from_recent_us = st.checkbox("Porcentajes desde el valor más reciente", False, key="show_percentage_from_recent_us")
        is_percentage_mode_us = show_percentage_us or show_percentage_from_recent_us
        use_log_scale_us = st.checkbox("Escala logarítmica en el eje Y", False, key="use_log_scale_us", disabled=is_percentage_mode_us) and not is_percentage_mode_us
        show_nominal_ghost_us = st.checkbox("Incluir línea fantasma con el valor nominal", False, key="show_nominal_ghost_us")

        if tickers_input_us:
            fig, fig_mpl, nominal_dict, adjusted_dict, ticker_var_map, errors = stock_adjuster.graficar_activos_ajustados(
                tickers_input=tickers_input_us, sma_period=sma_period_us, plot_start_date=plot_start_date_us,
                daily_cpi_serie=daily_us_cpi, source=source, moneda="USD", colors=COLORS,
                is_percentage_mode=is_percentage_mode_us, show_percentage_from_recent=show_percentage_from_recent_us,
                use_log_scale=use_log_scale_us, show_nominal_ghost=show_nominal_ghost_us,
                siempre_ajustar=True, plot_end_date=plot_end_date_us,
                line_width=DATA_LINE_WIDTH, opciones=OPCIONES_PNG,
            )
            for err in errors:
                st.error(err)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Versión Matplotlib (más liviana para celular):**")
            st.pyplot(fig_mpl)

# ---- Cálculos Personalizados (Ratios) ----
elif tool == "Cálculos Personalizados (Ratios)":
    st.subheader("Cálculos o Ratios Personalizados")
    st.markdown(
        """
Definí expresiones matemáticas sobre los tickers que ya cargaste en
**"Ajustadora de Acciones por Inflación (Argentina)"** (corré esa herramienta
primero, con los tickers que quieras usar acá).

**Ejemplo:** `META*(YPFD.BA / YPF)/20`

- Usá los tickers tal como los ingresaste ahí (incluyendo `.BA` si corresponde).
- Los tickers con puntos (`.`) se reemplazan automáticamente por guiones bajos
  (`_`) al evaluar la expresión.
- Podés usar operadores matemáticos básicos: `+`, `-`, `*`, `/`, `**`, etc.
        """
    )

    nominal_dict = st.session_state.get('sa_nominal_ar')
    ticker_var_map = st.session_state.get('sa_var_map_ar')

    if not nominal_dict or not ticker_var_map:
        st.warning("Primero generá un gráfico en 'Ajustadora de Acciones por Inflación (Argentina)' con los tickers que quieras combinar.")
    else:
        custom_expression = st.text_input(
            "Expresión personalizada:", placeholder="Por ejemplo: META*(YPFD.BA / YPF)/20", key="custom_expression_input",
        )
        custom_title = st.text_input("Título personalizado del gráfico (opcional):", key="custom_title_input")
        show_percentage = st.checkbox("Mostrar como porcentaje", False, key="custom_show_percentage")
        show_percentage_from_recent = st.checkbox("Porcentaje desde el valor más reciente", False, key="custom_show_percentage_recent")
        use_log_scale = st.checkbox("Escala logarítmica", False, key="custom_use_log_scale")

        if custom_expression:
            try:
                daily_cpi_ar = data_sources.cargar_cpi("AR")
                fig = stock_adjuster.evaluate_custom_expression(
                    custom_expression, nominal_dict, ticker_var_map, daily_cpi_ar, COLORS,
                    custom_title=custom_title, show_percentage=show_percentage,
                    show_percentage_from_recent=show_percentage_from_recent, use_log_scale=use_log_scale,
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                available_vars = ', '.join(ticker_var_map.values())
                st.error(f"Error al evaluar la expresión: {e}\n\nVariables disponibles: {available_vars}")

# ---- Análisis de Volatilidad ----
elif tool == "Análisis de Volatilidad":
    st.subheader("Comparación de Volatilidad Histórica Ajustada por Inflación y Precio Ajustado (Argentina)")
    source = st.selectbox("Fuente de datos", FUENTES_DATOS, index=0)
    selected_ticker = st.text_input("Ticker a analizar (cualquiera, ej: AAPL, AAPL.BA):", key="selected_ticker_input")

    daily_cpi_ar = data_sources.cargar_cpi("AR")
    if daily_cpi_ar.empty:
        st.error("No se pudo cargar el IPC de Argentina.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            vol_start = st.date_input(
                "Fecha de inicio:", min_value=daily_cpi_ar.index.min().date(), max_value=daily_cpi_ar.index.max().date(),
                value=(daily_cpi_ar.index.max() - timedelta(days=365)).date(), key="vol_comparison_start_date_input",
            )
        with col2:
            vol_end = st.date_input(
                "Fecha de fin:", min_value=vol_start, max_value=daily_cpi_ar.index.max().date(),
                value=daily_cpi_ar.index.max().date(), key="vol_comparison_end_date_input",
            )
        volatility_window = st.number_input("Ventana para la volatilidad histórica (en períodos):", min_value=1, value=20, key="volatility_window_input")

        if selected_ticker:
            fig, latest_vol = stock_adjuster.build_volatility_figure(
                selected_ticker, vol_start, vol_end, source, daily_cpi_ar, COLORS, volatility_window=int(volatility_window),
            )
            if fig is None:
                st.error(f"No se encontraron datos suficientes para {selected_ticker}.")
            else:
                st.write(f"**Volatilidad Histórica Ajustada por Inflación (ventana {volatility_window}):** {latest_vol:.2%}")
                st.plotly_chart(fig, use_container_width=True)

# ---- Ratio entre activos ----
elif tool == "Ratio entre activos":
    pairs = load_ratio_pairs()
    preset_labels = ["(ninguno)"] + [f"{p['main']} / {p['compare']} ({p['source']})" for p in pairs]

    selected_pair_label = st.selectbox("Ratio predefinido (ratios.json)", preset_labels)
    main_ticker = st.text_input("Ticker principal (manual)", "")
    compare_ticker = st.text_input("Ticker comparado (manual)", "")
    start_year = st.number_input("Año de inicio (opcional)", min_value=1900, max_value=2100, value=2015)

    if st.button("Generar ratio"):
        main = None
        compare = None
        source = "yfinance"

        if selected_pair_label != "(ninguno)":
            idx = preset_labels.index(selected_pair_label) - 1
            p = pairs[idx]
            main, compare, source = p["main"], p["compare"], p["source"]

        if main_ticker.strip() and compare_ticker.strip():
            main = main_ticker.strip().upper()
            compare = compare_ticker.strip().upper()
            # keep source from preset or default yfinance

        if not main or not compare:
            st.warning("Elegí un par predefinido o ingresá ambos tickers manualmente.")
        else:
            # Se guarda el par activo para que el simulador siga visible al tocar sus controles
            st.session_state["ratio_active"] = {
                "main": main,
                "compare": compare,
                "source": source,
                "start_year": int(start_year) if start_year else None,
            }

    active = st.session_state.get("ratio_active")
    if active:
        fig = build_ratio_figure(
            active["main"],
            active["compare"],
            source=active["source"],
            start_year=active["start_year"],
        )
        if fig is None:
            st.warning("No se pudo generar el gráfico de ratio (datos insuficientes).")
        else:
            st.plotly_chart(fig, use_container_width=True)
            prices = get_ratio_prices(active["main"], active["compare"], active["start_year"])
            if prices is not None:
                render_ratio_simulator(prices[0], prices[1], active["main"], active["compare"])

# ---- Retorno total (acciones locales, CEDEARs y bonos en BYMA) ----
elif tool == "Retorno total (Merval y bonos)":
    st.caption("Acciones y bonos en pesos (GGAL, AL30), en dólares (AL30D, GD35D). Datos: Data912. "
               "Máximo recomendado: 6 tickers.")
    tr_tickers = st.text_input("Tickers separados por coma", "BYMA, AL30D", key="tr_tickers")
    col1, col2, col3 = st.columns(3)
    tr_start = col1.date_input("Desde", datetime.now() - timedelta(days=730),
                               min_value=datetime(2000, 1, 1), key="tr_start")
    tr_end = col2.date_input("Hasta", datetime.now(), min_value=datetime(2000, 1, 1), key="tr_end")
    tr_moneda = col3.selectbox("Moneda", TR_MONEDAS, key="tr_moneda")
    tr_precio = st.checkbox("Mostrar también solo precio (línea punteada)", True, key="tr_precio")

    if st.button("Generar retorno total"):
        with st.spinner("Descargando y ajustando..."):
            path, resumen, log, avisos = run_total_return(
                [t for t in tr_tickers.split(",") if t.strip()], tr_start, tr_end, tr_moneda, tr_precio)
        for aviso in avisos:
            st.warning(aviso)
        if path:
            show_chart(path)
            st.dataframe(resumen, hide_index=True)
            if not log.empty:
                with st.expander("Eventos aplicados (control de fechas ex)"):
                    st.dataframe(log, hide_index=True)
