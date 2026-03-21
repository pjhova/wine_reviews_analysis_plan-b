"""
Wine Reviews Analytics Dashboard
Basado en wine_reviews_analysis.ipynb
Dataset: WineEnthusiast / Kaggle (130k reseñas)
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import re, json, os
from collections import Counter
from scipy import stats
import joblib

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score,
    silhouette_score,
)

# ── Helper: hex a rgba (Plotly no acepta hex de 8 dígitos) ───────────────────
def _rgba(hex_color, alpha=0.4):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

# ── Tema Plotly consistente con el estilo original ───────────────────────────
BEIGE_C = "#fdf8f5"

def _theme(fig, height=380, showlegend=False, rmargin=80):
    fig.update_layout(
        height=height, showlegend=showlegend,
        paper_bgcolor=BEIGE_C, plot_bgcolor=BEIGE_C,
        font=dict(family="Inter, sans-serif", color="#2c0a0a", size=12),
        margin=dict(l=16, r=rmargin, t=44, b=16),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font_size=11),
    )
    fig.update_xaxes(gridcolor="#ead5cc", linecolor="#d0b8b0", zerolinecolor="#d0b8b0", tickfont_size=11)
    fig.update_yaxes(gridcolor="#ead5cc", linecolor="#d0b8b0", zerolinecolor="#d0b8b0", tickfont_size=11)
    return fig

def _theme_ng(fig, height=380, showlegend=False):
    _theme(fig, height, showlegend)
    fig.update_xaxes(showgrid=False); fig.update_yaxes(showgrid=False)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wine Reviews Analytics",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;1,400&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.title-block { padding: 1.2rem 0 0.4rem; }
.main-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2.8rem; font-weight: 600;
    color: #1a0505; letter-spacing: -0.5px; line-height: 1.1;
}
.main-sub {
    font-size: 0.88rem; color: #9e8080;
    font-weight: 300; letter-spacing: 0.8px;
    text-transform: uppercase; margin-top: 4px;
}
.sec-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.55rem; font-weight: 600;
    color: #2c0a0a; border-left: 3px solid #7b1d1d;
    padding-left: 10px; margin: 1.4rem 0 0.8rem;
}
.kpi-outer {
    background: #fdf8f5;
    border: 0.5px solid #e8d5cc;
    border-radius: 10px;
    padding: 16px 18px; text-align: center;
}
.kpi-val  { font-size: 1.9rem; font-weight: 600; color: #7b1d1d; line-height: 1; }
.kpi-lbl  { font-size: 0.72rem; color: #a08080; text-transform: uppercase;
             letter-spacing: 0.7px; margin-top: 3px; }
.kpi-dlt  { font-size: 0.78rem; color: #c0504d; margin-top: 2px; }
hr.wine   { border: none; border-top: 0.5px solid #e8d5cc; margin: 1.6rem 0; }
[data-testid="stSidebar"] { background: #160404; }
[data-testid="stSidebar"] * { color: #f0e4e0 !important; }
[data-testid="stSidebar"] .stRadio > label { color: #c8a8a0 !important; font-size: 0.78rem !important;
    text-transform: uppercase; letter-spacing: 0.6px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
URL      = ("https://www.dropbox.com/scl/fi/7laiaar0s26dvl7ntxjsq/"
            "winemag-data-130k-v2.csv?rlkey=69ebdi1tuz0gk8weunpedeifx&st=pip59vuw&dl=1")
THRESHOLD    = 90
WINE_DARK    = "#7b1d1d"
WINE_MID     = "#c0504d"
WINE_LIGHT   = "#e8d5cc"
NAVY         = "#1a3a5c"
BEIGE        = "#fdf8f5"
CLUSTER_PAL  = {
    "Perfil A — Vino premium":  "#1a3a5c",
    "Perfil B — Vino selecto":  "#2e6da4",
    "Perfil C — Vino estándar": "#7fb3d3",
    "Perfil D — Vino básico":   "#d6eaf8",
    "Sin datos":                "#ddd",
}
STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","are","was","were","this","that","it","its","as","from","by","has",
    "have","had","be","been","into","through","some","wine","which",
}

FEATURE_COLS = [
    "price_log","price_imputed",
    "desc_length","desc_word_count","word_density",
    "taster_avg_rating","taster_review_count",
    "country_freq","variety_freq","province_freq",
    "country_target_enc","variety_target_enc",
    "value_score",
]

COUNTRIES  = ["Argentina","Australia","Austria","Chile","France","Germany",
              "Italy","New Zealand","Portugal","Spain","US"]
VARIETIES  = ["Cabernet Sauvignon","Chardonnay","Merlot","Nebbiolo","Pinot Gris",
              "Pinot Noir","Riesling","Rosé","Sauvignon Blanc","Syrah","Tempranillo"]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS — style
# ─────────────────────────────────────────────────────────────────────────────
def kpi(label, val, delta=None):
    d = f'<div class="kpi-dlt">{delta}</div>' if delta else ""
    st.markdown(f"""
    <div class="kpi-outer">
        <div class="kpi-val">{val}</div>
        <div class="kpi-lbl">{label}</div>{d}
    </div>""", unsafe_allow_html=True)

def sec(title): st.markdown(f'<div class="sec-title">{title}</div>', unsafe_allow_html=True)
def hr():        st.markdown('<hr class="wine">', unsafe_allow_html=True)

# fig_style reemplazado por _theme() de Plotly

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Cargando dataset desde Dropbox…")
def load_raw():
    df = pd.read_csv(URL)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["quality_binary"] = (df["points"] >= THRESHOLD).astype(int)
    df["quality_class"]  = df["quality_binary"].map({1:"Alta Calidad",0:"Calidad Estándar"})
    df["desc_length"]     = df["description"].fillna("").apply(len)
    df["desc_word_count"] = df["description"].fillna("").apply(lambda x: len(x.split()))
    taster_avg = df.groupby("taster_name")["points"].transform("mean")
    taster_cnt = df.groupby("taster_name")["points"].transform("count")
    df["taster_avg_rating"]   = taster_avg.fillna(df["points"].mean())
    df["taster_review_count"] = taster_cnt.fillna(1)
    return df

@st.cache_data(show_spinner="Aplicando feature engineering…")
def build_features(_df):
    """Feature engineering idéntico al notebook."""
    fe = _df.copy()
    variety_med = fe.groupby("variety")["price"].transform("median")
    fe["price_imputed"] = fe["price"].fillna(variety_med).fillna(fe["price"].median())
    fe["price_log"]     = np.log1p(fe["price_imputed"])
    fe["value_score"]   = fe["points"] / np.log1p(fe["price_imputed"] + 1)
    fe["word_density"]  = fe["desc_word_count"] / (fe["desc_length"] + 1)

    for col in ["country","variety","province"]:
        freq = fe[col].value_counts(normalize=True).to_dict()
        fe[f"{col}_freq"] = fe[col].map(freq).fillna(0)

    gm = fe["quality_binary"].mean()
    k  = 50
    for col in ["country","variety"]:
        gs = fe.groupby(col)["quality_binary"].agg(["sum","count"])
        gs["sm"] = (gs["sum"] + k*gm) / (gs["count"] + k)
        fe[f"{col}_target_enc"] = fe[col].map(gs["sm"]).fillna(gm)

    return fe

@st.cache_resource(show_spinner="Cargando modelos desde disco…")
def load_models(_df_fe):
    """
    Carga los artefactos guardados por el notebook (celda 9.1).
    Archivos esperados en la misma carpeta que este script:
      - modelo_wine_reviews_gb.pkl
      - modelo_wine_reviews_rf.pkl
      - scaler_wine_reviews.pkl
      - config_wine_reviews.json
    """
    base = os.path.dirname(os.path.abspath(__file__))

    clf_gb = joblib.load(os.path.join(base, "modelo_wine_reviews_gb.pkl"))
    clf_rf = joblib.load(os.path.join(base, "modelo_wine_reviews_rf.pkl"))
    scaler = joblib.load(os.path.join(base, "scaler_wine_reviews.pkl"))

    with open(os.path.join(base, "config_wine_reviews.json")) as f:
        cfg = json.load(f)

    thr_gb = float(cfg.get("optimal_threshold_gb", cfg.get("optimal_threshold", 0.5)))
    thr_rf = float(cfg.get("optimal_threshold_rf", 0.5))

    # Reconstruir X_test / y_test con el mismo split del notebook
    X = _df_fe[FEATURE_COLS].copy()
    y = _df_fe["quality_binary"].copy()
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]
    Xs = pd.DataFrame(scaler.transform(X), columns=FEATURE_COLS, index=X.index)
    _, Xte, _, yte = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)

    yp_rf  = clf_rf.predict(Xte);  ypr_rf = clf_rf.predict_proba(Xte)
    yp_gb  = clf_gb.predict(Xte);  ypr_gb = clf_gb.predict_proba(Xte)

    thrs   = np.linspace(0, 1, 50)
    f1_rf  = [f1_score(yte, (ypr_rf[:,1]>=t).astype(int), zero_division=0) for t in thrs]
    f1_gb  = [f1_score(yte, (ypr_gb[:,1]>=t).astype(int), zero_division=0) for t in thrs]

    return dict(
        scaler=scaler, clf_rf=clf_rf, clf_gb=clf_gb,
        Xtr_bal=None, ytr_bal=None, Xte=Xte, yte=yte,
        yp_rf=yp_rf,  ypr_rf=ypr_rf,
        yp_gb=yp_gb,  ypr_gb=ypr_gb,
        yp_rf_opt=(ypr_rf[:,1] >= thr_rf).astype(int),
        yp_gb_opt=(ypr_gb[:,1] >= thr_gb).astype(int),
        thr_rf=thr_rf, thr_gb=thr_gb,
        thrs=thrs, f1_rf=f1_rf, f1_gb=f1_gb,
    )

@st.cache_resource(show_spinner="Ejecutando clustering (K-Means sobre 130k vinos)…")
def run_clustering(_df_fe):
    """K-Means idéntico al notebook con muestra para silhouette."""
    cf = ["price_log","desc_length","taster_avg_rating",
          "country_freq","variety_freq","value_score"]
    Xc = _df_fe[cf].dropna()
    sc = StandardScaler()
    Xcs = sc.fit_transform(Xc)

    np.random.seed(42)
    sidx = np.random.choice(len(Xcs), size=min(5000, len(Xcs)), replace=False)
    Xsil = Xcs[sidx]

    inertias, silhouettes = [], []
    for k in range(2, 9):
        km  = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(Xcs)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(Xsil, lbl[sidx]))

    km4 = KMeans(n_clusters=4, random_state=42, n_init=10)
    lbl4 = km4.fit_predict(Xcs)
    _df_fe.loc[Xc.index, "cluster"] = lbl4
    _df_fe["cluster"] = _df_fe["cluster"].fillna(-1).astype(int)
    sil4 = silhouette_score(Xsil, lbl4[sidx])

    ci = _df_fe[_df_fe["cluster"] >= 0]
    pm = ci.groupby("cluster")["points"].mean().sort_values()
    label_map = {
        pm.index[0]: "Perfil D — Vino básico",
        pm.index[1]: "Perfil C — Vino estándar",
        pm.index[2]: "Perfil B — Vino selecto",
        pm.index[3]: "Perfil A — Vino premium",
    }
    _df_fe["cluster_label"] = _df_fe["cluster"].map(label_map).fillna("Sin datos")

    return dict(
        df_fe=_df_fe, inertias=inertias, silhouettes=silhouettes,
        sil4=sil4, label_map=label_map,
    )

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🍷 Wine Reviews")
    st.markdown("---")
    page = st.radio("Sección", [
        "Resumen ejecutivo",
        "EDA — Distribuciones",
        "EDA — Correlaciones & Texto",
        "Clustering",
        "Modelos — Entrenamiento",
        "Modelos — Evaluación",
        "Pronósticos",
    ])
    st.markdown("---")
    st.markdown(
        "<small>WineEnthusiast · 130k reseñas<br>Kaggle Dataset · 2017</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
df_raw = load_raw()
df_fe  = build_features(df_raw)
p      = load_models(df_fe)
cl     = run_clustering(df_fe)
df_fe  = cl["df_fe"]

high = int(df_raw["quality_binary"].sum())
low  = len(df_raw) - high

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
  <div class="main-title">Wine Reviews Analytics Dashboard</div>
  <div class="main-sub">WineEnthusiast · 130k reseñas · Clustering + Clasificación · Gradient Boosting</div>
</div>
""", unsafe_allow_html=True)
hr()

# ═════════════════════════════════════════════════════════════════════════════
# 1. RESUMEN EJECUTIVO
# ═════════════════════════════════════════════════════════════════════════════
if page == "Resumen ejecutivo":
    sec("KPIs del dataset")
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: kpi("Reseñas", f"{len(df_raw):,}")
    with c2: kpi("Países", f"{df_raw['country'].nunique()}")
    with c3: kpi("Variedades", f"{df_raw['variety'].nunique()}")
    with c4: kpi("Puntuación media", f"{df_raw['points'].mean():.1f}", f"±{df_raw['points'].std():.1f}")
    with c5: kpi("Alta calidad (≥90)", f"{high:,}", f"{high/len(df_raw)*100:.1f}%")
    with c6: kpi("Precio mediano", f"${df_raw['price'].median():.0f}")

    hr()
    sec("Distribución de puntuaciones")
    col1, col2 = st.columns([1.6, 1])
    with col1:
        pts_d = df_raw["points"].value_counts().sort_index().reset_index()
        pts_d.columns = ["pts", "count"]
        x_vals  = pts_d["pts"].tolist()
        y_vals  = pts_d["count"].tolist()
        colors  = [WINE_DARK if q >= THRESHOLD else "#c9a89a" for q in x_vals]
        labels  = [f"{v:,}" for v in y_vals]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=x_vals, y=y_vals,
            marker_color=colors, marker_line_color="white", marker_line_width=1.2,
            width=0.75,
            text=labels, textposition="outside",
            textfont=dict(size=7.5, color="#555"), cliponaxis=False,
            showlegend=False,
        ))
        # Línea threshold como scatter invisible para que aparezca en leyenda
        fig.add_trace(go.Scatter(
            x=[THRESHOLD - 0.5, THRESHOLD - 0.5], y=[0, max(y_vals) * 1.15],
            mode="lines", line=dict(color=WINE_DARK, width=1.5, dash="dash"),
            name=f"Threshold={THRESHOLD}",
        ))
        fig.update_layout(
            title="Distribución de puntuaciones (rojo oscuro = Alta Calidad ≥90)",
            xaxis_title="Puntuación", yaxis_title="Reseñas",
            showlegend=True,
            legend=dict(x=0.78, y=0.98, bgcolor="rgba(0,0,0,0)"),
            yaxis=dict(range=[0, max(y_vals) * 1.22]),
        )
        _theme(fig, height=340, rmargin=40); st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure(go.Pie(
            labels=["Calidad Estándar (<90)", "Alta Calidad (≥90)"],
            values=[low, high],
            marker=dict(colors=["#c9a89a", WINE_DARK], line=dict(color="white", width=3)),
            textinfo="label+percent", textfont_size=12, hole=0, sort=False,
        ))
        fig.update_layout(title="Clasificación binaria", showlegend=False)
        _theme_ng(fig, height=340); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Estadísticas descriptivas")
    desc = df_raw[["points","price","desc_length","desc_word_count"]].describe().round(3).T
    st.dataframe(desc.style.background_gradient(subset=["mean"], cmap="Reds"), use_container_width=True)

    hr()
    sec("Valores faltantes por variable")
    miss = df_raw.isnull().sum()
    miss_pct = (miss / len(df_raw) * 100).round(2)
    miss_df = pd.DataFrame({"Faltantes": miss, "Porcentaje (%)": miss_pct})
    miss_df = miss_df[miss_df["Faltantes"] > 0].sort_values("Faltantes", ascending=False)
    st.dataframe(miss_df.style.bar(subset=["Porcentaje (%)"], color=WINE_MID+"66"), use_container_width=True)

    hr()
    sec("Top 15 países y variedades")
    col1, col2 = st.columns(2)
    for col, grp, title, color in [
        (col1, df_raw["country"].value_counts().head(15), "Top 15 países por reseñas", NAVY),
        (col2, df_raw["variety"].value_counts().head(15), "Top 15 variedades por reseñas", "#2e7d32"),
    ]:
        with col:
            df_plot = grp.reset_index(); df_plot.columns = ["nombre","count"]
            df_plot = df_plot.sort_values("count")
            fig = go.Figure(go.Bar(
                x=df_plot["count"], y=df_plot["nombre"], orientation="h",
                marker_color=color, marker_line_width=0, opacity=0.88,
                text=df_plot["count"].apply(lambda v: f"{v:,.0f}"),
                textposition="outside", textfont=dict(size=9, color="#555"), cliponaxis=False,
            ))
            fig.update_layout(title=title, xaxis_title="Nº reseñas", showlegend=False)
            _theme(fig, height=450, rmargin=70); st.plotly_chart(fig, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# 2. EDA — DISTRIBUCIONES
# ═════════════════════════════════════════════════════════════════════════════
elif page == "EDA — Distribuciones":
    sec("Análisis univariado — variable numérica")
    var_sel = st.selectbox("Selecciona variable",
                           ["points","price","desc_length","desc_word_count"], index=0)
    data = df_raw[var_sel].dropna()
    if var_sel == "price": data = data[data < 300]

    col1, col2 = st.columns(2)
    with col1:
        data_arr = data.values  # numpy array para cálculos
        kde_x = np.linspace(data_arr.min(), data_arr.max(), 300)
        kde_y = stats.gaussian_kde(data_arr)(kde_x)
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=data_arr.tolist(), nbinsx=40, histnorm="probability density",
            marker_color=WINE_DARK, opacity=0.72,
            marker_line_color="white", marker_line_width=0.8,
            name="Histograma",
        ))
        fig.add_trace(go.Scatter(
            x=kde_x.tolist(), y=kde_y.tolist(), mode="lines",
            line=dict(color=WINE_MID, width=2.5), name="KDE",
        ))
        fig.add_vline(x=float(data_arr.mean()), line_color="#333", line_dash="dash",
            annotation_text=f"Media: {data_arr.mean():.2f}", annotation_position="top right")
        fig.add_vline(x=float(np.median(data_arr)), line_color="#777", line_dash="dot",
            annotation_text=f"Mediana: {np.median(data_arr):.2f}", annotation_position="top left")
        fig.update_layout(title=f"Distribución — {var_sel}", barmode="overlay")
        _theme(fig, height=320, showlegend=True); st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = go.Figure(go.Box(
            y=data_arr.tolist(), name=var_sel,
            marker_color=WINE_DARK, line_color=WINE_DARK,
            fillcolor=_rgba(WINE_DARK, 0.3), boxmean=True,
        ))
        fig.update_layout(title=f"Boxplot — {var_sel}", showlegend=False)
        _theme(fig, height=320); st.plotly_chart(fig, use_container_width=True)

    sk = stats.skew(data); kt = stats.kurtosis(data)
    tipo = "Simétrica" if abs(sk)<0.5 else ("Asimétrica derecha" if sk>0 else "Asimétrica izquierda")
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Media",     f"{data.mean():.3f}")
    with c2: kpi("Mediana",   f"{data.median():.3f}")
    with c3: kpi("Asimetría", f"{sk:.3f}", tipo)
    with c4: kpi("Curtosis",  f"{kt:.3f}")

    hr()
    sec("Distribuciones — todas las variables numéricas")
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=["points","price (<300)","desc_length","desc_word_count"])
    for (r,c_), col in zip([(1,1),(1,2),(2,1),(2,2)],
                            ["points","price","desc_length","desc_word_count"]):
        d = df_raw[col].dropna()
        if col == "price": d = d[d<300]
        d_arr = d.values
        kx = np.linspace(d_arr.min(), d_arr.max(), 200)
        fig.add_trace(go.Histogram(
            x=d_arr.tolist(), nbinsx=35, histnorm="probability density",
            marker_color=WINE_DARK, opacity=0.72,
            marker_line_color="white", marker_line_width=0.5, showlegend=False,
        ), row=r, col=c_)
        fig.add_trace(go.Scatter(
            x=kx.tolist(), y=stats.gaussian_kde(d_arr)(kx).tolist(), mode="lines",
            line=dict(color=WINE_MID, width=2), showlegend=False,
        ), row=r, col=c_)
    fig.update_layout(title="Distribuciones de variables numéricas")
    _theme(fig, height=520); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Puntuación media por catador (≥200 reseñas)")
    taster_avg = (df_raw.groupby("taster_name")["points"]
                  .agg(["mean","count"]).dropna()
                  .query("count >= 200").sort_values("mean").reset_index())
    fig = go.Figure(go.Bar(
        x=taster_avg["mean"].tolist(), y=taster_avg["taster_name"].tolist(), orientation="h",
        marker_color=WINE_DARK, opacity=0.88, marker_line_width=0,
        text=taster_avg["mean"].apply(lambda v: f"{v:.1f}").tolist(),
        textposition="outside", textfont=dict(size=10, color="#444"), cliponaxis=False,
    ))
    fig.add_vline(x=float(df_raw["points"].mean()), line_color=NAVY, line_dash="dash",
        annotation_text=f"Media global: {df_raw['points'].mean():.1f}", annotation_position="top right")
    fig.update_layout(title="Sesgo del catador — puntuación promedio",
                      xaxis_title="Puntuación promedio", showlegend=False,
                      xaxis=dict(range=[86, 92]))
    _theme(fig, height=420, rmargin=80); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Puntuación promedio por rango de precio")
    df_clean = df_raw.dropna(subset=["price"]).copy()
    df_clean["price_bin"] = pd.cut(df_clean["price"],
        bins=[0,15,30,50,100,200,300,10000],
        labels=["<15","15-30","30-50","50-100","100-200","200-300",">300"])
    ps = df_clean.groupby("price_bin", observed=True)["points"].agg(["mean","std"]).reset_index()
    fig = go.Figure(go.Bar(
        x=ps["price_bin"].astype(str).tolist(), y=ps["mean"].tolist(),
        error_y=dict(type="data", array=ps["std"].tolist(), visible=True, color="#555"),
        marker_color=WINE_DARK, opacity=0.88, marker_line_width=0,
        text=ps["mean"].apply(lambda v: f"{v:.1f}").tolist(),
        textposition="outside", textfont=dict(size=10, color="#444"), cliponaxis=False,
    ))
    fig.add_hline(y=THRESHOLD, line_color="red", line_dash="dash",
        annotation_text=f"Threshold={THRESHOLD}")
    fig.update_layout(title="Puntuación por rango de precio",
                      xaxis_title="Rango precio (USD)", yaxis_title="Puntuación promedio",
                      showlegend=False)
    _theme(fig, height=340, rmargin=60); st.plotly_chart(fig, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# 3. EDA — CORRELACIONES & TEXTO
# ═════════════════════════════════════════════════════════════════════════════
elif page == "EDA — Correlaciones & Texto":
    sec("Matriz de correlación")
    num_cols = ["points","price","desc_length","desc_word_count",
                "taster_avg_rating","taster_review_count"]
    corr_m = df_raw[num_cols].corr()
    fig = go.Figure(go.Heatmap(
        z=corr_m.values.tolist(), x=corr_m.columns.tolist(), y=corr_m.index.tolist(),
        colorscale="RdBu", zmin=-1, zmax=1, zmid=0,
        text=corr_m.values.tolist(), texttemplate="%{text:.2f}",
        textfont_size=10, colorbar_title="r",
    ))
    fig.update_layout(title="Correlaciones entre variables numéricas")
    _theme_ng(fig, height=420); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Correlación con la variable objetivo (points)")
    cp = corr_m["points"].drop("points").sort_values().reset_index()
    cp.columns = ["variable","r"]
    cp["color"] = cp["r"].apply(lambda v: WINE_DARK if v > 0 else NAVY)
    fig = go.Figure(go.Bar(
        x=cp["r"].tolist(), y=cp["variable"].tolist(), orientation="h",
        marker_color=cp["color"].tolist(), opacity=0.88, marker_line_width=0,
        text=cp["r"].apply(lambda v: f"{v:+.3f}").tolist(),
        textposition="outside", textfont=dict(size=10, color="#444"), cliponaxis=False,
    ))
    fig.add_vline(x=0, line_color="#888", line_width=0.8)
    fig.add_vline(x=0.15,  line_color=WINE_DARK, line_dash="dash",
                  annotation_text="|r|=0.15", annotation_position="top right")
    fig.add_vline(x=-0.15, line_color=NAVY, line_dash="dash")
    fig.update_layout(title="Pearson r con points", showlegend=False)
    _theme(fig, height=320, rmargin=90); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Puntuación por país y variedad")
    col1, col2 = st.columns(2)
    top15c = df_raw["country"].value_counts().head(15).index
    top15v = df_raw["variety"].value_counts().head(15).index
    for col, sub, grp_col, title, color in [
        (col1, df_raw[df_raw["country"].isin(top15c)], "country", "Puntuación media por país", NAVY),
        (col2, df_raw[df_raw["variety"].isin(top15v)], "variety", "Puntuación media por variedad", "#2e7d32"),
    ]:
        with col:
            g = sub.groupby(grp_col)["points"].mean().sort_values().reset_index()
            g.columns = [grp_col, "mean"]
            fig = go.Figure(go.Bar(
                x=g["mean"].tolist(), y=g[grp_col].tolist(), orientation="h",
                marker_color=color, opacity=0.88, marker_line_width=0,
                text=g["mean"].apply(lambda v: f"{v:.1f}").tolist(),
                textposition="outside", textfont=dict(size=10, color="#444"), cliponaxis=False,
            ))
            fig.add_vline(x=float(df_raw["points"].mean()), line_color="red",
                          line_dash="dash", line_width=1.2,
                          annotation_text=f"Media: {df_raw['points'].mean():.1f}")
            fig.update_layout(title=title, xaxis_title="Puntuación promedio",
                              showlegend=False, xaxis=dict(range=[80, 93]))
            _theme(fig, height=460, rmargin=80); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Análisis de texto — palabras más frecuentes en reseñas")
    st.caption("Se calculan las 20 palabras más frecuentes por clase sobre una muestra de 20k reseñas para mayor rapidez.")

    @st.cache_data
    def compute_top_words(_df, n=20, sample=20000):
        sub = _df.sample(n=min(sample, len(_df)), random_state=42)
        result = {}
        for cls, lbl in [(1,"Alta Calidad (≥90)"), (0,"Calidad Estándar (<90)")]:
            text = " ".join(sub[sub["quality_binary"]==cls]["description"].fillna(""))
            words = re.findall(r"\b[a-z]+\b", text.lower())
            filtered = [w for w in words if w not in STOPWORDS and len(w) > 3]
            result[lbl] = Counter(filtered).most_common(n)
        return result

    top_words = compute_top_words(df_raw)
    col1_tw, col2_tw = st.columns(2)
    for col_tw, (lbl, tw), color in zip([col1_tw, col2_tw], top_words.items(), [WINE_DARK, NAVY]):
        with col_tw:
            ws = [w for w, _ in tw]; cs = [c for _, c in tw]
            fig = go.Figure(go.Bar(
                x=cs[::-1], y=ws[::-1], orientation="h",
                marker_color=color, opacity=0.88, marker_line_width=0,
                text=[f"{v:,}" for v in cs[::-1]],
                textposition="outside", textfont=dict(size=9, color="#555"), cliponaxis=False,
            ))
            fig.update_layout(title=f"Top 20 palabras — {lbl}", xaxis_title="Frecuencia", showlegend=False)
            _theme(fig, height=500, rmargin=70); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Sesgo del catador")
    ts = (df_raw.groupby("taster_name")
          .agg(media=("points","mean"), pct_alta=("quality_binary","mean"),
               n=("points","count"), avg_price=("price","mean"))
          .dropna().query("n >= 200"))
    st.dataframe(
        ts.style.background_gradient(subset=["media","pct_alta"], cmap="Reds")
              .format({"media":"{:.2f}","pct_alta":"{:.2%}","avg_price":"${:.0f}","n":"{:,.0f}"}),
        use_container_width=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# 4. CLUSTERING
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Clustering":
    sec("Selección de k — método del codo + silhouette (muestra 5k)")
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Scatter(x=list(range(2,9)), y=cl["inertias"], mode="lines+markers",
            line=dict(color=WINE_DARK, width=2), marker=dict(size=7, color=WINE_DARK)))
        fig.update_layout(title="Método del codo", xaxis_title="k", yaxis_title="Inercia", showlegend=False)
        _theme(fig, height=300); st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = go.Figure(go.Scatter(x=list(range(2,9)), y=cl["silhouettes"], mode="lines+markers",
            line=dict(color="#2e7d32", width=2), marker=dict(size=7, color="#2e7d32")))
        fig.add_hline(y=cl["sil4"], line_color=WINE_DARK, line_dash="dash",
                      annotation_text=f"k=4: {cl['sil4']:.3f}")
        fig.update_layout(title="Silhouette por k (muestra)", xaxis_title="k",
                          yaxis_title="Silhouette Score", showlegend=False)
        _theme(fig, height=300); st.plotly_chart(fig, use_container_width=True)

    c1,c2,c3,c4,c5 = st.columns(5)
    sub_cl = df_fe[df_fe["cluster"]>=0]
    with c1: kpi("Silhouette (k=4)", f"{cl['sil4']:.4f}", ">0.3 = estructura razonable")
    for i, (cid, lbl) in enumerate(cl["label_map"].items()):
        n = (sub_cl["cluster"]==cid).sum()
        with [c2,c3,c4,c5][i]: kpi(lbl.split("—")[0].strip(), f"{n:,}", f"{sub_cl[sub_cl['cluster']==cid]['quality_binary'].mean()*100:.1f}% alta calidad")

    hr()
    sec("Segmentación: Precio log vs Puntuación")
    col1, col2 = st.columns(2)
    sample_vis = sub_cl.sample(n=min(8000, len(sub_cl)), random_state=42).reset_index(drop=True)
    with col1:
        fig = go.Figure()
        for lbl, color in CLUSTER_PAL.items():
            if lbl == "Sin datos":
                continue
            sub_s = sample_vis[sample_vis["cluster_label"] == lbl]
            if len(sub_s) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=sub_s["price_log"].tolist(), y=sub_s["points"].tolist(),
                mode="markers", name=lbl,
                marker=dict(color=color, size=4, opacity=0.45),
            ))
        fig.add_hline(y=THRESHOLD, line_color="red", line_dash="dash", line_width=1, opacity=0.6)
        fig.update_layout(title="Clusters: precio vs puntuación",
                          xaxis_title="log(1+Precio)", yaxis_title="Puntuación")
        _theme(fig, height=420, showlegend=True); st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        for cid, lbl in cl["label_map"].items():
            sub_c = sub_cl[sub_cl["cluster"]==cid]["points"]
            ck = next((k for k in CLUSTER_PAL if lbl in k), "Sin datos")
            chx = CLUSTER_PAL.get(ck, "#ccc")
            fig.add_trace(go.Box(y=sub_c.tolist(), name=lbl.split("—")[0].strip(),
                marker_color=chx, line_color=chx,
                fillcolor=_rgba(chx, 0.5), boxmean=True, showlegend=False))
        fig.update_layout(title="Distribución de puntuación por perfil", yaxis_title="Puntuación")
        _theme(fig, height=420, rmargin=40); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Perfil promedio por cluster")
    cp = sub_cl.groupby("cluster_label").agg(
        media_pts=("points","mean"), media_precio=("price_imputed","mean"),
        media_desc=("desc_length","mean"), pct_alta=("quality_binary","mean"),
        n=("points","count")
    ).round(2)
    cp["pct_alta"] = (cp["pct_alta"]*100).round(1)
    cp.columns = ["Media puntos","Media precio","Media long. desc","% Alta calidad","N vinos"]
    st.dataframe(
        cp.style.background_gradient(subset=["% Alta calidad"], cmap="RdYlGn"),
        use_container_width=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# 5. MODELOS — ENTRENAMIENTO
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Modelos — Entrenamiento":
    sec("Pipeline de preprocesamiento")
    st.markdown("""
    El pipeline es idéntico al notebook:
    1. **Feature engineering** — imputación de precio, log-transform, frecuencia y target encoding de país/variedad
    2. **StandardScaler** — ajustado sobre todo el conjunto antes del split
    3. **Train/test split** 80/20 estratificado
    4. **SMOTE** — balanceo solo sobre entrenamiento
    """)
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Features",        str(len(FEATURE_COLS)))
    with c2: kpi("Modelos",         "RF + GB (cargados)")
    with c3: kpi("Test set",        f"{len(p['Xte']):,}")
    with c4: kpi("Threshold GB",    f"{p['thr_gb']:.2f}")

    hr()
    sec("Importancia de features — Random Forest")
    fi_rf = pd.DataFrame({"Feature":FEATURE_COLS,
                           "Importancia":p["clf_rf"].feature_importances_}
                          ).sort_values("Importancia")
    fig = go.Figure(go.Bar(
        x=fi_rf["Importancia"], y=fi_rf["Feature"], orientation="h",
        marker_color=WINE_DARK, opacity=0.88, marker_line_width=0,
        text=fi_rf["Importancia"].apply(lambda v: f"{v:.3f}"),
        textposition="outside", textfont=dict(size=9, color="#444"), cliponaxis=False,
    ))
    fig.update_layout(title="Feature importance — Random Forest",
                      xaxis_title="Importancia relativa", showlegend=False)
    _theme(fig, height=420, rmargin=70); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Importancia de features — Gradient Boosting")
    fi_gb = pd.DataFrame({"Feature":FEATURE_COLS,
                           "Importancia":p["clf_gb"].feature_importances_}
                          ).sort_values("Importancia", ascending=False)
    col1, col2 = st.columns(2)
    with col1:
        top10 = fi_gb.head(10).sort_values("Importancia")
        fig = go.Figure(go.Bar(
            x=top10["Importancia"], y=top10["Feature"], orientation="h",
            marker_color=WINE_DARK, opacity=0.88, marker_line_width=0,
            text=top10["Importancia"].apply(lambda v: f"{v:.3f}"),
            textposition="outside", textfont=dict(size=9, color="#444"), cliponaxis=False,
        ))
        fig.update_layout(title="Top 10 — Gradient Boosting",
                          xaxis_title="Importancia relativa", showlegend=False)
        _theme(fig, height=380, rmargin=70); st.plotly_chart(fig, use_container_width=True)
    with col2:
        cum = fi_gb["Importancia"].cumsum().values
        fig = go.Figure(go.Scatter(x=list(range(1,len(cum)+1)), y=cum*100,
            mode="lines+markers", line=dict(color=WINE_DARK, width=2), marker=dict(size=6)))
        fig.add_hline(y=80, line_color="red",    line_dash="dash", annotation_text="80%")
        fig.add_hline(y=95, line_color="orange", line_dash="dash", annotation_text="95%")
        fig.update_layout(title="Importancia acumulada — GB",
                          xaxis_title="Nº features", yaxis_title="Importancia acumulada (%)", showlegend=False)
        _theme(fig, height=380); st.plotly_chart(fig, use_container_width=True)

    n80 = int((cum>=0.80).argmax())+1; n95 = int((cum>=0.95).argmax())+1
    c1,c2 = st.columns(2)
    with c1: kpi("Features para 80% importancia", str(n80))
    with c2: kpi("Features para 95% importancia", str(n95))

    hr()
    sec("Matrices de confusión")
    col1, col2 = st.columns(2)
    for col, pred, title, cs in [
        (col1, p["yp_rf"], "Random Forest",     [[0,BEIGE_C],[1,NAVY]]),
        (col2, p["yp_gb"], "Gradient Boosting", [[0,BEIGE_C],[1,WINE_DARK]]),
    ]:
        with col:
            cm = confusion_matrix(p["yte"], pred)
            lbls = ["Estándar","Alta"]
            fig = go.Figure(go.Heatmap(
                z=cm[::-1].tolist(), x=lbls, y=lbls[::-1], colorscale=cs,
                text=cm[::-1].tolist(), texttemplate="%{text:,}", textfont_size=20, showscale=False,
            ))
            fig.update_layout(title=f"Conf. matrix — {title}",
                              xaxis_title="Predicción", yaxis_title="Real")
            _theme_ng(fig, height=300); st.plotly_chart(fig, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# 6. MODELOS — EVALUACIÓN
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Modelos — Evaluación":
    sec("Métricas en conjunto de prueba")
    gb_met = {
        "Accuracy":  accuracy_score(p["yte"], p["yp_gb_opt"]),
        "Precision": precision_score(p["yte"], p["yp_gb_opt"], zero_division=0),
        "Recall":    recall_score(p["yte"], p["yp_gb_opt"], zero_division=0),
        "F1":        f1_score(p["yte"], p["yp_gb_opt"], zero_division=0),
        "ROC-AUC":   roc_auc_score(p["yte"], p["ypr_gb"][:,1]),
    }
    rf_met = {
        "Accuracy":  accuracy_score(p["yte"], p["yp_rf"]),
        "Precision": precision_score(p["yte"], p["yp_rf"]),
        "Recall":    recall_score(p["yte"], p["yp_rf"]),
        "F1":        f1_score(p["yte"], p["yp_rf"]),
        "ROC-AUC":   roc_auc_score(p["yte"], p["ypr_rf"][:,1]),
    }
    cols = st.columns(5)
    for i, m in enumerate(["Accuracy","Precision","Recall","F1","ROC-AUC"]):
        with cols[i]: kpi(f"GB {m}", f"{gb_met[m]:.3f}", f"RF: {rf_met[m]:.3f}")

    hr()
    col1, col2 = st.columns(2)
    with col1:
        sec("Curva ROC")
        fpr_rf,tpr_rf,_ = roc_curve(p["yte"], p["ypr_rf"][:,1])
        fpr_gb,tpr_gb,_ = roc_curve(p["yte"], p["ypr_gb"][:,1])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr_rf.tolist(), y=tpr_rf.tolist(), mode="lines",
            line=dict(color="#607d8b", width=2), name=f"RF  (AUC={rf_met['ROC-AUC']:.3f})"))
        fig.add_trace(go.Scatter(x=fpr_gb.tolist(), y=tpr_gb.tolist(), mode="lines",
            line=dict(color=WINE_DARK, width=2), name=f"GB  (AUC={gb_met['ROC-AUC']:.3f})"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
            line=dict(color="#aaa", width=1, dash="dash"), showlegend=False))
        fig.update_layout(title="Curva ROC", xaxis_title="FPR", yaxis_title="TPR")
        _theme(fig, height=360, showlegend=True); st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Curva Precision-Recall")
        prec_rf,rec_rf,_ = precision_recall_curve(p["yte"], p["ypr_rf"][:,1])
        prec_gb,rec_gb,_ = precision_recall_curve(p["yte"], p["ypr_gb"][:,1])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec_rf.tolist(), y=prec_rf.tolist(), mode="lines",
            line=dict(color="#607d8b", width=2), name=f"RF  (AUC={auc(rec_rf,prec_rf):.3f})"))
        fig.add_trace(go.Scatter(x=rec_gb.tolist(), y=prec_gb.tolist(), mode="lines",
            line=dict(color=WINE_DARK, width=2), name=f"GB  (AUC={auc(rec_gb,prec_gb):.3f})"))
        fig.update_layout(title="Curva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
        _theme(fig, height=360, showlegend=True); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Tuning de threshold — F1 Score (interactivo)")
    thr_sel = st.slider("Mover threshold para ver impacto en F1",
                        0.0, 1.0, float(round(p["thr_gb"], 2)), 0.02)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(p["thrs"]), y=list(p["f1_rf"]), mode="lines",
        line=dict(color="#607d8b", width=2), name="Random Forest"))
    fig.add_trace(go.Scatter(x=list(p["thrs"]), y=list(p["f1_gb"]), mode="lines",
        line=dict(color=WINE_DARK, width=2), name="Gradient Boosting"))
    fig.add_vline(x=p["thr_rf"], line_color="#607d8b", line_dash="dash",
                  annotation_text=f"RF ópt. {p['thr_rf']:.2f}")
    fig.add_vline(x=p["thr_gb"], line_color=WINE_DARK, line_dash="dash",
                  annotation_text=f"GB ópt. {p['thr_gb']:.2f}")
    fig.add_vline(x=thr_sel, line_color="orange", line_width=2.5,
                  annotation_text=f"Sel. {thr_sel:.2f}")
    fig.update_layout(title="F1-Score vs Threshold", xaxis_title="Threshold", yaxis_title="F1-Score")
    _theme(fig, height=340, showlegend=True); st.plotly_chart(fig, use_container_width=True)

    y_custom = (p["ypr_gb"][:,1] >= thr_sel).astype(int)
    c1,c2,c3 = st.columns(3)
    with c1: kpi("F1 (threshold seleccionado)", f"{f1_score(p['yte'],y_custom,zero_division=0):.3f}")
    with c2: kpi("Precision", f"{precision_score(p['yte'],y_custom,zero_division=0):.3f}")
    with c3: kpi("Recall",    f"{recall_score(p['yte'],y_custom,zero_division=0):.3f}")

    hr()
    sec("Tabla resumen de modelos")
    rows = []
    for lbl, ypred, yproba, thr in [
        ("Random Forest (0.50)",            p["yp_rf"],     p["ypr_rf"], 0.50),
        (f"Random Forest ({p['thr_rf']:.2f})", p["yp_rf_opt"], p["ypr_rf"], p["thr_rf"]),
        ("Gradient Boost (0.50)",           p["yp_gb"],     p["ypr_gb"], 0.50),
        (f"Gradient Boost ({p['thr_gb']:.2f})", p["yp_gb_opt"], p["ypr_gb"], p["thr_gb"]),
    ]:
        rows.append({
            "Modelo":    lbl,
            "Accuracy":  round(accuracy_score(p["yte"], ypred), 4),
            "Precision": round(precision_score(p["yte"], ypred, zero_division=0), 4),
            "Recall":    round(recall_score(p["yte"], ypred, zero_division=0), 4),
            "F1":        round(f1_score(p["yte"], ypred, zero_division=0), 4),
            "ROC-AUC":   round(roc_auc_score(p["yte"], yproba[:,1]), 4),
        })
    st.dataframe(
        pd.DataFrame(rows).style
          .highlight_max(subset=["Accuracy","Precision","Recall","F1","ROC-AUC"],
                         color="#f5d0c8")
          .format({c:"{:.4f}" for c in ["Accuracy","Precision","Recall","F1","ROC-AUC"]}),
        use_container_width=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# 7. PRONÓSTICOS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Pronósticos":
    sec("Predicción sobre un vino nuevo")
    st.caption("Ingresa las características del vino para obtener una predicción con el modelo Gradient Boosting.")

    col1, col2, col3 = st.columns(3)
    with col1:
        price      = st.slider("Precio (USD)",           5.0, 500.0, 35.0, 1.0)
        desc_len   = st.slider("Longitud descripción",   60, 500, 210, 5)
        desc_words = st.slider("Palabras en descripción",10, 100, 38, 1)
        country    = st.selectbox("País", COUNTRIES, index=COUNTRIES.index("France"))
    with col2:
        variety    = st.selectbox("Variedad", VARIETIES, index=VARIETIES.index("Chardonnay"))
        taster_avg = st.slider("Puntuación media del catador", 82.0, 94.0, 88.5, 0.1)
        taster_cnt = st.slider("Nº reseñas del catador", 50, 5000, 800, 50)

    # Build feature vector idéntico al notebook build_features_new
    gm = float(df_fe["quality_binary"].mean())
    def _enc(col, val, df):
        return df[col].value_counts(normalize=True).get(val, 0.001)
    def _tgt(col, val, df):
        sub = df[df[col]==val]["quality_binary"]
        return float(sub.mean()) if len(sub)>0 else gm

    feat_vec = pd.DataFrame([[
        np.log1p(price), price,
        desc_len, desc_words, desc_words/(desc_len+1),
        taster_avg, taster_cnt,
        _enc("country",  country,  df_fe),
        _enc("variety",  variety,  df_fe),
        0.01,
        _tgt("country",  country,  df_fe),
        _tgt("variety",  variety,  df_fe),
        88.0/np.log1p(price+1),
    ]], columns=FEATURE_COLS)

    feat_sc = p["scaler"].transform(feat_vec)
    proba   = p["clf_gb"].predict_proba(feat_sc)[0][1]
    pred    = int(proba >= p["thr_gb"])
    label   = "Alta Calidad (≥90)" if pred==1 else "Calidad Estándar (<90)"
    color   = "#3d8b3d" if pred==1 else "#c0504d"

    hr()
    sec("Resultado de la predicción")
    _, cm, _ = st.columns([1, 2, 1])
    with cm:
        st.markdown(f"""
        <div style="background:{color}12;border:2px solid {color};border-radius:14px;
                    padding:28px;text-align:center;margin:8px 0 16px;">
            <div style="font-family:'Cormorant Garamond',serif;font-size:1.6rem;
                        color:{color};font-weight:600;">{label}</div>
            <div style="font-size:2.8rem;font-weight:700;color:{color};margin:6px 0;">
                {proba*100:.1f}%</div>
            <div style="color:#888;font-size:0.82rem;">
                probabilidad de ser Alta Calidad<br>
                threshold óptimo: {p['thr_gb']:.2f}
            </div>
        </div>""", unsafe_allow_html=True)
        st.progress(float(proba))

    hr()
    sec("Comparación — 4 perfiles predefinidos del notebook")
    perfiles = [
        dict(nombre="Vino A — Básico",   price=10,  desc_len=120, desc_words=22,
             country="US",     variety="Merlot",      taster_avg=86.0, taster_cnt=200),
        dict(nombre="Vino B — Estándar", price=35,  desc_len=210, desc_words=38,
             country="France", variety="Chardonnay",  taster_avg=88.5, taster_cnt=800),
        dict(nombre="Vino C — Selecto",  price=80,  desc_len=290, desc_words=52,
             country="Italy",  variety="Nebbiolo",    taster_avg=90.2, taster_cnt=1500),
        dict(nombre="Vino D — Premium",  price=200, desc_len=350, desc_words=65,
             country="France", variety="Pinot Noir",  taster_avg=91.5, taster_cnt=3000),
    ]
    results = []
    for pf in perfiles:
        fv = pd.DataFrame([[
            np.log1p(pf["price"]), pf["price"],
            pf["desc_len"], pf["desc_words"], pf["desc_words"]/(pf["desc_len"]+1),
            pf["taster_avg"], pf["taster_cnt"],
            _enc("country", pf["country"], df_fe),
            _enc("variety", pf["variety"], df_fe), 0.01,
            _tgt("country", pf["country"], df_fe),
            _tgt("variety", pf["variety"], df_fe),
            88.0/np.log1p(pf["price"]+1),
        ]], columns=FEATURE_COLS)
        pr = p["clf_gb"].predict_proba(p["scaler"].transform(fv))[0][1]
        results.append({"Perfil": pf["nombre"], "Prob. Alta (%)": round(pr*100,1),
                         "Predicción": "Alta Calidad" if pr>=p["thr_gb"] else "Calidad Estándar"})

    rdf = pd.DataFrame(results)
    fig = go.Figure(go.Bar(
        x=rdf["Prob. Alta (%)"], y=rdf["Perfil"], orientation="h",
        marker_color=[WINE_DARK if r>=p["thr_gb"]*100 else "#c9a89a" for r in rdf["Prob. Alta (%)"]],
        opacity=0.9, marker_line_width=0,
        text=rdf["Prob. Alta (%)"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside", textfont=dict(size=11, color="#333"), cliponaxis=False,
    ))
    fig.add_vline(x=50, line_color="#888", line_dash="dash", line_width=1)
    fig.add_vline(x=p["thr_gb"]*100, line_color=WINE_DARK, line_dash="dash", line_width=1.5,
                  annotation_text=f"Threshold {p['thr_gb']*100:.0f}%")
    fig.update_layout(title="Predicción por perfil — Gradient Boosting",
                      xaxis_title="Probabilidad de Alta Calidad (%)",
                      xaxis_range=[0, 115], showlegend=False)
    _theme(fig, height=280, rmargin=80); st.plotly_chart(fig, use_container_width=True)

    hr()
    sec("Impacto económico de errores del modelo")
    col1, col2 = st.columns(2)
    with col1: costo_fp = st.number_input("Costo por Falso Positivo (USD)", value=25, min_value=1)
    with col2: costo_fn = st.number_input("Costo por Falso Negativo (USD)", value=12, min_value=1)

    cm_ = confusion_matrix(p["yte"], p["yp_gb_opt"])
    tn, fp_, fn_, tp_ = cm_.ravel()
    costo_total = fp_*costo_fp + fn_*costo_fn
    costo_sin   = (tp_+fn_)*costo_fn
    ahorro      = costo_sin - costo_total

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Falsos Positivos", f"{fp_:,}", f"×${costo_fp} = ${fp_*costo_fp:,}")
    with c2: kpi("Falsos Negativos", f"{fn_:,}", f"×${costo_fn} = ${fn_*costo_fn:,}")
    with c3: kpi("Costo total c/modelo", f"${costo_total:,}")
    with c4: kpi("Ahorro vs sin modelo", f"${ahorro:,}",
                 "positivo = modelo conviene" if ahorro>0 else "negativo = revisar threshold")

    hr()
    sec("Análisis geográfico y de valor")
    col1, col2 = st.columns(2)
    top15c = df_raw["country"].value_counts().head(15).index
    with col1:
        qa = (df_raw[df_raw["country"].isin(top15c)]
              .groupby("country")["quality_binary"].mean().sort_values().reset_index())
        qa.columns = ["country","pct"]
        fig = go.Figure(go.Bar(
            x=qa["pct"]*100, y=qa["country"], orientation="h",
            marker_color=NAVY, opacity=0.88, marker_line_width=0,
            text=qa["pct"].apply(lambda v: f"{v*100:.1f}%"),
            textposition="outside", textfont=dict(size=10, color="#444"), cliponaxis=False,
        ))
        fig.update_layout(title="% Alta Calidad por país",
                          xaxis_title="% Alta Calidad (≥90)", showlegend=False)
        _theme(fig, height=440, rmargin=70); st.plotly_chart(fig, use_container_width=True)
    with col2:
        vs = (df_fe[df_fe["country"].isin(top15c)]
              .groupby("country")["value_score"].median().sort_values().reset_index())
        vs.columns = ["country","vs"]
        fig = go.Figure(go.Bar(
            x=vs["vs"], y=vs["country"], orientation="h",
            marker_color="#2e7d32", opacity=0.88, marker_line_width=0,
            text=vs["vs"].apply(lambda v: f"{v:.1f}"),
            textposition="outside", textfont=dict(size=10, color="#444"), cliponaxis=False,
        ))
        fig.update_layout(title="Relación calidad-precio por país",
                          xaxis_title="Value score mediano", showlegend=False)
        _theme(fig, height=440, rmargin=70); st.plotly_chart(fig, use_container_width=True)
