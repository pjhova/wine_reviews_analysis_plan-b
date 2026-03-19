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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from scipy import stats

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score,
    silhouette_score,
)
from imblearn.over_sampling import SMOTE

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

def fig_style(fig, axes=None):
    fig.patch.set_facecolor(BEIGE)
    axs = axes if axes is not None else fig.get_axes()
    if not hasattr(axs, "__iter__"): axs = [axs]
    for ax in np.array(axs).flat:
        ax.set_facecolor(BEIGE)
        for spine in ["top","right"]:    ax.spines[spine].set_visible(False)
        for spine in ["left","bottom"]:  ax.spines[spine].set_color("#d0b8b0")
        ax.tick_params(colors="#666")
        for item in [ax.xaxis.label, ax.yaxis.label, ax.title]:
            item.set_color("#2c0a0a")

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

@st.cache_resource(show_spinner="Entrenando modelos (RF + GB)…")
def train_models(_df_fe):
    """Pipeline idéntico al notebook: scaler → split → SMOTE → RF + GB."""
    X = _df_fe[FEATURE_COLS].copy()
    y = _df_fe["quality_binary"].copy()
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    scaler = StandardScaler()
    Xs = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLS, index=X.index)

    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)

    smote = SMOTE(random_state=42, k_neighbors=5)
    Xtr_b, ytr_b = smote.fit_resample(Xtr, ytr)

    clf_rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1)
    clf_rf.fit(Xtr_b, ytr_b)

    clf_gb = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=6,
        min_samples_split=10, min_samples_leaf=5,
        subsample=0.8, random_state=42)
    clf_gb.fit(Xtr_b, ytr_b)

    yp_rf = clf_rf.predict(Xte);  ypr_rf = clf_rf.predict_proba(Xte)
    yp_gb = clf_gb.predict(Xte);  ypr_gb = clf_gb.predict_proba(Xte)

    thrs = np.linspace(0, 1, 50)
    f1_rf = [f1_score(yte,(ypr_rf[:,1]>=t).astype(int),zero_division=0) for t in thrs]
    f1_gb = [f1_score(yte,(ypr_gb[:,1]>=t).astype(int),zero_division=0) for t in thrs]
    thr_rf = thrs[np.argmax(f1_rf)]
    thr_gb = thrs[np.argmax(f1_gb)]
    yp_rf_opt = (ypr_rf[:,1] >= thr_rf).astype(int)
    yp_gb_opt = (ypr_gb[:,1] >= thr_gb).astype(int)

    return dict(
        scaler=scaler, clf_rf=clf_rf, clf_gb=clf_gb,
        Xtr_bal=Xtr_b, ytr_bal=ytr_b, Xte=Xte, yte=yte,
        yp_rf=yp_rf, ypr_rf=ypr_rf,
        yp_gb=yp_gb, ypr_gb=ypr_gb,
        yp_rf_opt=yp_rf_opt, yp_gb_opt=yp_gb_opt,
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
p      = train_models(df_fe)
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
        pts_d = df_raw["points"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 3.5))
        colors = [WINE_DARK if q >= THRESHOLD else "#c9a89a" for q in pts_d.index]
        bars = ax.bar(pts_d.index, pts_d.values, color=colors, edgecolor="white", linewidth=1.2, width=0.75)
        for b, v in zip(bars, pts_d.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+150,
                    f"{v:,}", ha="center", fontsize=7.5, color="#555")
        ax.axvline(THRESHOLD-0.5, color=WINE_DARK, linestyle="--", linewidth=1.5, label=f"Threshold={THRESHOLD}")
        ax.set_xlabel("Puntuación"); ax.set_ylabel("Reseñas")
        ax.set_title("Distribución de puntuaciones (rojo oscuro = Alta Calidad ≥90)", fontsize=10)
        ax.legend(fontsize=8); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([low, high],
               labels=["Calidad Estándar\n(<90)","Alta Calidad\n(≥90)"],
               colors=["#c9a89a", WINE_DARK],
               autopct="%1.1f%%", startangle=90,
               wedgeprops={"edgecolor":"white","linewidth":2})
        ax.set_title("Clasificación binaria", fontsize=10)
        fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax.barh(grp.index[::-1], grp.values[::-1], color=color, alpha=0.85)
            ax.set_xlabel("Nº reseñas"); ax.set_title(title, fontsize=10, fontweight="bold")
            ax.grid(alpha=0.3, axis="x"); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(data, bins=40, alpha=0.75, color=WINE_DARK, edgecolor="white", density=True)
        data.plot(kind="density", ax=ax, color=WINE_MID, linewidth=2)
        ax.axvline(data.mean(),   color="#333", linestyle="--", linewidth=1.2, label=f"Media: {data.mean():.2f}")
        ax.axvline(data.median(), color="#888", linestyle=":",  linewidth=1.2, label=f"Mediana: {data.median():.2f}")
        ax.set_title(f"Distribución — {var_sel}", fontsize=10); ax.legend(fontsize=8)
        fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor(WINE_DARK+"55")
        bp["medians"][0].set_color(WINE_DARK); bp["medians"][0].set_linewidth(2)
        ax.set_title(f"Boxplot — {var_sel}", fontsize=10); ax.set_xticklabels([""])
        fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    sk = stats.skew(data); kt = stats.kurtosis(data)
    tipo = "Simétrica" if abs(sk)<0.5 else ("Asimétrica derecha" if sk>0 else "Asimétrica izquierda")
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Media",     f"{data.mean():.3f}")
    with c2: kpi("Mediana",   f"{data.median():.3f}")
    with c3: kpi("Asimetría", f"{sk:.3f}", tipo)
    with c4: kpi("Curtosis",  f"{kt:.3f}")

    hr()
    sec("Distribuciones — todas las variables numéricas")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.patch.set_facecolor(BEIGE)
    for idx, col in enumerate(["points","price","desc_length","desc_word_count"]):
        r, c = idx//2, idx%2; ax = axes[r,c]
        d = df_raw[col].dropna()
        if col == "price": d = d[d<300]
        ax.set_facecolor(BEIGE)
        ax.hist(d, bins=35, alpha=0.75, color=WINE_DARK, edgecolor="white", density=True)
        d.plot(kind="density", ax=ax, color=WINE_MID, linewidth=1.5)
        ax.set_title(col, fontsize=10, fontweight="bold", color="#2c0a0a")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.suptitle("Distribuciones de variables numéricas", fontsize=12, color="#2c0a0a")
    plt.tight_layout(); st.pyplot(fig)

    hr()
    sec("Puntuación media por catador (≥200 reseñas)")
    taster_avg = (df_raw.groupby("taster_name")["points"]
                  .agg(["mean","count"]).dropna()
                  .query("count >= 200").sort_values("mean"))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(taster_avg.index, taster_avg["mean"], color=WINE_DARK, alpha=0.85)
    ax.axvline(df_raw["points"].mean(), color=NAVY, linestyle="--",
               linewidth=1.5, label=f"Media global: {df_raw['points'].mean():.1f}")
    ax.set_xlabel("Puntuación promedio"); ax.legend(fontsize=9)
    ax.set_title("Sesgo del catador — puntuación promedio", fontsize=10, fontweight="bold")
    fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    hr()
    sec("Puntuación promedio por rango de precio")
    df_clean = df_raw.dropna(subset=["price"]).copy()
    df_clean["price_bin"] = pd.cut(df_clean["price"],
        bins=[0,15,30,50,100,200,300,10000],
        labels=["<15","15-30","30-50","50-100","100-200","200-300",">300"])
    ps = df_clean.groupby("price_bin", observed=True)["points"].agg(["mean","std"])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(ps.index, ps["mean"], color=WINE_DARK, alpha=0.85, edgecolor="white")
    ax.errorbar(range(len(ps)), ps["mean"], yerr=ps["std"],
                fmt="none", color="#333", capsize=4, linewidth=1)
    ax.axhline(THRESHOLD, color="red", linestyle="--", linewidth=1.5, label=f"Threshold={THRESHOLD}")
    ax.set_xlabel("Rango precio (USD)"); ax.set_ylabel("Puntuación promedio")
    ax.set_title("Puntuación por rango de precio", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

# ═════════════════════════════════════════════════════════════════════════════
# 3. EDA — CORRELACIONES & TEXTO
# ═════════════════════════════════════════════════════════════════════════════
elif page == "EDA — Correlaciones & Texto":
    sec("Matriz de correlación")
    num_cols = ["points","price","desc_length","desc_word_count",
                "taster_avg_rating","taster_review_count"]
    corr_m = df_raw[num_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_m, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
                linewidths=0.5, linecolor="white", vmin=-1, vmax=1,
                square=True, ax=ax, annot_kws={"size":8})
    ax.set_title("Correlaciones entre variables numéricas", fontsize=10, color="#2c0a0a")
    fig.patch.set_facecolor(BEIGE); ax.set_facecolor(BEIGE)
    plt.tight_layout(); st.pyplot(fig)

    hr()
    sec("Correlación con la variable objetivo (points)")
    cp = corr_m["points"].drop("points").sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(cp.index, cp.values,
            color=[WINE_DARK if v>0 else NAVY for v in cp.values], alpha=0.85)
    ax.axvline(0,   color="#888", linewidth=0.8)
    ax.axvline(0.15, color=WINE_DARK, linestyle="--", linewidth=1, alpha=0.6, label="|r|=0.15")
    ax.axvline(-0.15, color=NAVY, linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title("Pearson r con points", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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
            g = sub.groupby(grp_col)["points"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.barh(g.index, g.values, color=color, alpha=0.85)
            ax.axvline(df_raw["points"].mean(), color="red", linestyle="--", linewidth=1.2)
            ax.set_xlabel("Puntuación promedio"); ax.set_title(title, fontsize=10, fontweight="bold")
            fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(BEIGE)
    for ax, (lbl, tw), color in zip(
        axes, top_words.items(), [WINE_DARK, NAVY]
    ):
        ws = [w for w, _ in tw]; cs = [c for _, c in tw]
        ax.set_facecolor(BEIGE)
        ax.barh(ws[::-1], cs[::-1], color=color, alpha=0.85)
        ax.set_xlabel("Frecuencia"); ax.set_title(f"Top 20 palabras — {lbl}", fontsize=9, fontweight="bold", color="#2c0a0a")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.3, axis="x")
    plt.suptitle("Vocabulario característico por clase de calidad", fontsize=12, color="#2c0a0a")
    plt.tight_layout(); st.pyplot(fig)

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
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(2,9), cl["inertias"], "o-", color=WINE_DARK, linewidth=2, markersize=6)
        ax.set_xlabel("k"); ax.set_ylabel("Inercia"); ax.set_title("Método del codo", fontsize=10)
        fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(2,9), cl["silhouettes"], "o-", color="#2e7d32", linewidth=2, markersize=6)
        ax.axhline(cl["sil4"], color=WINE_DARK, linestyle="--",
                   linewidth=1.2, label=f"k=4: {cl['sil4']:.3f}")
        ax.set_xlabel("k"); ax.set_ylabel("Silhouette Score")
        ax.set_title("Silhouette por k (muestra)", fontsize=10); ax.legend(fontsize=8)
        fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    c1,c2,c3,c4 = st.columns(4)
    sub_cl = df_fe[df_fe["cluster"]>=0]
    with c1: kpi("Silhouette (k=4)", f"{cl['sil4']:.4f}", ">0.3 = estructura razonable")
    for i, (cid, lbl) in enumerate(cl["label_map"].items()):
        n = (sub_cl["cluster"]==cid).sum()
        with [c2,c3,c4][i]: kpi(lbl.split("—")[0].strip(), f"{n:,}", f"{sub_cl[sub_cl['cluster']==cid]['quality_binary'].mean()*100:.1f}% alta calidad")

    hr()
    sec("Segmentación: Precio log vs Puntuación")
    col1, col2 = st.columns(2)
    sample_vis = sub_cl.sample(n=min(8000, len(sub_cl)), random_state=42)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for lbl, grp in sample_vis.groupby("cluster_label"):
            short = lbl.split("—")[0].strip()
            col_key = next((k for k in CLUSTER_PAL if lbl in k), "Sin datos")
            ax.scatter(grp["price_log"], grp["points"],
                       color=CLUSTER_PAL.get(col_key, "#ccc"),
                       s=10, alpha=0.45, label=short, edgecolors="none")
        ax.axhline(THRESHOLD, color="red", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_xlabel("log(1 + Precio)"); ax.set_ylabel("Puntuación")
        ax.set_title("Clusters: precio vs puntuación", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7, loc="upper left"); fig_style(fig, ax)
        plt.tight_layout(); st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for i, (cid, lbl) in enumerate(cl["label_map"].items()):
            sub_c = sub_cl[sub_cl["cluster"]==cid]["points"]
            col_key = next((k for k in CLUSTER_PAL if lbl in k), "Sin datos")
            ax.boxplot(sub_c, positions=[i], patch_artist=True, widths=0.5,
                       boxprops=dict(facecolor=list(CLUSTER_PAL.values())[i], alpha=0.85),
                       medianprops=dict(color="white", linewidth=2))
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Perfil D","Perfil C","Perfil B","Perfil A"], fontsize=9)
        ax.set_ylabel("Puntuación")
        ax.set_title("Distribución de puntuación por perfil", fontsize=10, fontweight="bold")
        fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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
    with c1: kpi("Features", str(len(FEATURE_COLS)))
    with c2: kpi("Train balanceado", f"{len(p['Xtr_bal']):,}")
    with c3: kpi("Test", f"{len(p['Xte']):,}")
    with c4: kpi("Ratio tras SMOTE", "1:1")

    hr()
    sec("Importancia de features — Random Forest")
    fi_rf = pd.DataFrame({"Feature":FEATURE_COLS,
                           "Importancia":p["clf_rf"].feature_importances_}
                          ).sort_values("Importancia", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(fi_rf["Feature"][::-1], fi_rf["Importancia"][::-1],
            color=WINE_DARK, alpha=0.85)
    ax.set_xlabel("Importancia relativa")
    ax.set_title("Feature importance — Random Forest", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3, axis="x"); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    hr()
    sec("Importancia de features — Gradient Boosting")
    fi_gb = pd.DataFrame({"Feature":FEATURE_COLS,
                           "Importancia":p["clf_gb"].feature_importances_}
                          ).sort_values("Importancia", ascending=False)
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        top10 = fi_gb.head(10)
        ax.barh(top10["Feature"][::-1], top10["Importancia"][::-1],
                color=WINE_DARK, alpha=0.85)
        ax.set_xlabel("Importancia relativa")
        ax.set_title("Top 10 — Gradient Boosting", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3, axis="x"); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)
    with col2:
        cum = fi_gb["Importancia"].cumsum().values
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(range(1,len(cum)+1), cum*100, "o-", color=WINE_DARK, markersize=5)
        ax.axhline(80, color="red",    linestyle="--", linewidth=1, label="80%")
        ax.axhline(95, color="orange", linestyle="--", linewidth=1, label="95%")
        ax.set_xlabel("Nº features"); ax.set_ylabel("Importancia acumulada (%)")
        ax.set_title("Importancia acumulada — GB", fontsize=10, fontweight="bold")
        ax.legend(fontsize=9); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    n80 = int((cum>=0.80).argmax())+1; n95 = int((cum>=0.95).argmax())+1
    c1,c2 = st.columns(2)
    with c1: kpi("Features para 80% importancia", str(n80))
    with c2: kpi("Features para 95% importancia", str(n95))

    hr()
    sec("Matrices de confusión")
    col1, col2 = st.columns(2)
    for col, pred, title, cmap in [
        (col1, p["yp_rf"], "Random Forest", "Blues"),
        (col2, p["yp_gb"], "Gradient Boosting", "RdPu"),
    ]:
        with col:
            cm = confusion_matrix(p["yte"], pred)
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                        xticklabels=["Estándar","Alta"],
                        yticklabels=["Estándar","Alta"],
                        linewidths=0.5, linecolor="white")
            ax.set_title(f"Conf. matrix — {title}", fontsize=9, fontweight="bold")
            ax.set_xlabel("Predicción"); ax.set_ylabel("Real")
            fig.patch.set_facecolor(BEIGE); plt.tight_layout(); st.pyplot(fig)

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
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(fpr_rf, tpr_rf, color="#607d8b", linewidth=2,
                label=f"RF  (AUC={rf_met['ROC-AUC']:.3f})")
        ax.plot(fpr_gb, tpr_gb, color=WINE_DARK, linewidth=2,
                label=f"GB  (AUC={gb_met['ROC-AUC']:.3f})")
        ax.plot([0,1],[0,1],"k--", linewidth=1, alpha=0.4)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("Curva ROC", fontsize=10)
        ax.legend(fontsize=9); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    with col2:
        sec("Curva Precision-Recall")
        prec_rf,rec_rf,_ = precision_recall_curve(p["yte"], p["ypr_rf"][:,1])
        prec_gb,rec_gb,_ = precision_recall_curve(p["yte"], p["ypr_gb"][:,1])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(rec_rf, prec_rf, color="#607d8b", linewidth=2,
                label=f"RF  (AUC={auc(rec_rf,prec_rf):.3f})")
        ax.plot(rec_gb, prec_gb, color=WINE_DARK, linewidth=2,
                label=f"GB  (AUC={auc(rec_gb,prec_gb):.3f})")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Curva Precision-Recall", fontsize=10)
        ax.legend(fontsize=9); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

    hr()
    sec("Tuning de threshold — F1 Score (interactivo)")
    thr_sel = st.slider("Mover threshold para ver impacto en F1",
                        0.0, 1.0, float(round(p["thr_gb"], 2)), 0.02)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(p["thrs"], p["f1_rf"], color="#607d8b", linewidth=2, label="Random Forest")
    ax.plot(p["thrs"], p["f1_gb"], color=WINE_DARK, linewidth=2, label="Gradient Boosting")
    ax.axvline(p["thr_rf"], color="#607d8b", linestyle="--", linewidth=1,
               alpha=0.7, label=f"RF óptimo: {p['thr_rf']:.2f}")
    ax.axvline(p["thr_gb"], color=WINE_DARK, linestyle="--", linewidth=1,
               alpha=0.7, label=f"GB óptimo: {p['thr_gb']:.2f}")
    ax.axvline(thr_sel, color="orange", linestyle="-", linewidth=2,
               alpha=0.9, label=f"Seleccionado: {thr_sel:.2f}")
    ax.set_xlabel("Threshold"); ax.set_ylabel("F1-Score")
    ax.set_title("F1-Score vs Threshold", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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

    fig, ax = plt.subplots(figsize=(8, 3))
    names  = [r["Perfil"] for r in results]
    probas = [r["Prob. Alta (%)"]/100 for r in results]
    bar_colors = [WINE_DARK if pr>=p["thr_gb"] else "#c9a89a" for pr in probas]
    bars = ax.barh(names, [p2*100 for p2 in probas], color=bar_colors, alpha=0.9)
    ax.axvline(50,                 color="#888",   linestyle="--", linewidth=1, label="50%")
    ax.axvline(p["thr_gb"]*100,   color=WINE_DARK, linestyle="--", linewidth=1.5,
               label=f"Threshold óptimo {p['thr_gb']*100:.0f}%")
    for bar, pr in zip(bars, probas):
        ax.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2,
                f"{pr*100:.1f}%", va="center", fontsize=10)
    ax.set_xlim(0, 115); ax.set_xlabel("Probabilidad de Alta Calidad (%)")
    ax.set_title("Predicción por perfil — Gradient Boosting", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)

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
        qa = df_raw[df_raw["country"].isin(top15c)].groupby("country")["quality_binary"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(qa.index, qa.values*100, color=NAVY, alpha=0.85)
        ax.set_xlabel("% Alta Calidad (≥90)"); ax.set_title("% Alta Calidad por país", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3, axis="x"); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)
    with col2:
        vs = df_fe[df_fe["country"].isin(top15c)].groupby("country")["value_score"].median().sort_values()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(vs.index, vs.values, color="#2e7d32", alpha=0.85)
        ax.set_xlabel("Value score mediano (pts / log(precio))")
        ax.set_title("Relación calidad-precio por país", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3, axis="x"); fig_style(fig, ax); plt.tight_layout(); st.pyplot(fig)
