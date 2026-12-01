"""
Dashboard — Analyse Parallèle du Trafic Réseau
Apache Spark 3.5.3 + PySpark + MLlib
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, sys, time, tempfile, io, zipfile, json
from pathlib import Path
from datetime import datetime

# ---- Chemins absolus (ne dépendent plus du dossier de lancement) ----
BASE = Path(__file__).resolve().parent
for _p in (BASE / "src", BASE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
DEMO_PATH = BASE / "data" / "Midterm_53_group.csv"

# Même interpréteur pour Streamlit et pour les workers PySpark
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from traffic_schema import read_header  # noqa: E402

# =============================================================
# 1. CONFIGURATION PAGE
# =============================================================
st.set_page_config(
    page_title="Analyse Parallèle du Trafic Réseau",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon=None,
)

# =============================================================
# 2. SESSION STATE
# =============================================================
for _k, _v in {"results": None, "logs": [], "figures": {}, "spark_info": {},
               "upload_key": None, "upload_path": None, "zip_data": None}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def add_log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{ts}] {msg}")


# =============================================================
# 3. VARIABLES GLOBALES
# =============================================================
data_path = None
source_label = ""
n_workers = "Auto (tous les cœurs)"
seuil_scan = 50
seuil_pic_mo = 5
seuil_burst = 500

# =============================================================
# 4. CSS EXTERNE
# =============================================================
css_file = BASE / "styles.css"
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
else:
    st.warning("styles.css introuvable à la racine du projet.")

# =============================================================
# 5. HEADER
# =============================================================
st.markdown("""
<div class="main-header">
    <h1>Analyse Parallèle du Trafic Réseau</h1>
    <p class="tagline"></p>
    <div class="stack">
        <span class="chip">Apache Spark 3.5.3</span>
        <span class="chip">PySpark</span>
        <span class="chip">MLlib</span>
        <span class="chip">Python 3.11.9</span>
        <span class="chip">OpenJDK 11.0.25</span>
    </div>
</div>
""", unsafe_allow_html=True)

# =============================================================
# 6. FEATURE CARDS
# =============================================================
st.markdown("""
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-icon">
            <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
        </div>
        <div class="feature-label">Analyse réseau</div>
        <div class="feature-value">IP · Ports · Protocoles</div>
        <div class="feature-desc">Extraction des adresses, ports et volumes échangés dans la capture.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">
            <svg viewBox="0 0 24 24"><rect x="2" y="3" width="6" height="6"/><rect x="16" y="3" width="6" height="6"/><rect x="9" y="15" width="6" height="6"/><path d="M5 9v3h14V9M12 12v3"/></svg>
        </div>
        <div class="feature-label">Parallélisme</div>
        <div class="feature-value">Spark local[*]</div>
        <div class="feature-desc">Répartition des paquets entre plusieurs tâches parallèles distribuées.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">
            <svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg>
        </div>
        <div class="feature-label">Détection</div>
        <div class="feature-value">Scans · Pics · Rafales</div>
        <div class="feature-desc">Identification des comportements anormaux par seuils et fenêtres temporelles.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">
            <svg viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="M7 14l4-4 4 4 5-5"/></svg>
        </div>
        <div class="feature-label">Performance</div>
        <div class="feature-value">Speedup · Scalabilité</div>
        <div class="feature-desc">Étude expérimentale comparant l'exécution séquentielle et parallèle.</div>
    </div>
</div>
""", unsafe_allow_html=True)

# =============================================================
# 7. SIDEBAR
# =============================================================
with st.sidebar:
    st.markdown("### Source de données")
    uploaded_file = st.file_uploader(
        "Charger un fichier CSV",
        type=["csv"],
        help="Format Wireshark : Time, Source, No., Destination, Protocol, Length, Info",
    )
    use_demo = st.checkbox(
        "Utiliser le dataset de démonstration",
        value=(uploaded_file is None),
        help="Midterm_53_group.csv — 394 136 paquets, 370 Mo",
    )

    st.markdown("### Seuils de détection")
    seuil_scan = st.slider("Scan de ports — destinations distinctes", 10, 500, 50, 10)
    st.caption("Défaut : 50 destinations distinctes")
    seuil_pic_mo = st.slider("Pic de trafic — volume (Mo)", 1, 100, 5, 1)
    st.caption("Défaut : 5 Mo cumulés")
    seuil_burst = st.slider("Rafale — paquets par 10 secondes", 50, 5000, 500, 50)
    st.caption("Défaut : 500 paquets / 10 s")

    st.markdown("### Exécution parallèle")
    n_workers = st.selectbox(
        "Nombre de workers Spark",
        options=["Auto (tous les cœurs)", 1, 2, 4, 8, 12],
        index=0,
    )

    st.markdown("---")
    run_btn = st.button("LANCER L'ANALYSE", use_container_width=True,
                        type="primary", key="run_analysis_btn")
    st.caption("Cliquez pour traiter le dataset sélectionné.")

    if st.button("Réinitialiser", use_container_width=True, key="reset_btn"):
        st.session_state.results = None
        st.session_state.logs = []
        st.session_state.figures = {}
        st.session_state.spark_info = {}
        st.session_state.zip_data = None
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="color:#64748b;font-size:0.72rem;line-height:1.7;
                font-family:'JetBrains Mono',monospace;padding:0.5rem 0;">
        <strong style="color:#94a3b8;">STACK</strong><br>
        Spark 3.5.3 · PySpark<br>
        MLlib · K-means<br>
        Java 11 · Python 3.11<br><br>
        <strong style="color:#94a3b8;">FORMAT CSV</strong><br>
        Time · Source · No.<br>
        Destination · Protocol<br>
        Length · Info
    </div>
    """, unsafe_allow_html=True)

# =============================================================
# 8. GESTION FICHIER (le fichier temporaire n'est créé qu'une fois)
# =============================================================
if uploaded_file is not None:
    key = (uploaded_file.name, uploaded_file.size)
    if st.session_state.upload_key != key or not st.session_state.upload_path \
            or not os.path.exists(st.session_state.upload_path):
        old = st.session_state.upload_path
        if old and os.path.exists(old):
            try:
                os.remove(old)
            except OSError:
                pass
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="wb")
        tmp.write(uploaded_file.getbuffer())
        tmp.close()
        st.session_state.upload_path = tmp.name
        st.session_state.upload_key = key
    data_path = st.session_state.upload_path
    source_label = uploaded_file.name
elif use_demo and DEMO_PATH.exists():
    data_path = str(DEMO_PATH)
    source_label = "Midterm_53_group.csv (démo)"
elif use_demo:
    st.warning(f"Dataset de démonstration introuvable : {DEMO_PATH}")


@st.cache_data(show_spinner=False)
def count_rows(path, mtime):
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return max(n - 1, 0)


# =============================================================
# 9. FONCTION ANALYSE
# =============================================================
def run_analysis(path, seuil_scan, seuil_pic_mo, seuil_burst, n_workers):
    import parallel, sequential

    parallel.SEUIL_PORTS_SCAN = seuil_scan
    parallel.SEUIL_BYTES_PIC = seuil_pic_mo * 1024 * 1024
    parallel.SEUIL_PAQUETS_BURST = seuil_burst
    sequential.SEUIL_DEST_SCAN = seuil_scan
    sequential.SEUIL_BYTES_PIC = seuil_pic_mo * 1024 * 1024
    sequential.SEUIL_BURST = seuil_burst

    add_log(f"Source : {path}")
    add_log("Démarrage analyse séquentielle (Python pur)")
    seq = sequential.analyze(path)
    t_seq = seq["temps"]          # même chronomètre interne que le débit
    add_log(f"Séquentiel OK — {t_seq:.2f}s — {seq['paquets']:,} paquets — {seq['debit_paquets_s']:,.0f} pkt/s")

    workers = None if n_workers == "Auto (tous les cœurs)" else int(n_workers)
    add_log(f"Démarrage analyse parallèle Spark (workers={workers or 'auto'})")
    try:
        par = parallel.analyze(path, workers)
    except Exception:
        try:  # ne jamais laisser une session Spark cassée pour le prochain lancement
            from pyspark.sql import SparkSession
            s = SparkSession.getActiveSession()
            if s:
                s.stop()
        except Exception:
            pass
        raise
    t_par = par["temps"]
    add_log(f"Parallèle OK — {t_par:.2f}s — {par['paquets']:,} paquets — {par['debit_paquets_s']:,.0f} pkt/s")
    add_log(f"Speedup : {t_seq / t_par:.2f}×" if t_par else "Speedup : n/a")
    add_log(f"Anomalies : {len(par['scans'])} scans, {len(par['pics'])} pics, {len(par['bursts'])} rafales")

    # Cohérence réelle séquentiel / parallèle (remplace l'ancien "100 %" codé en dur)
    match = {
        "scans": {s: n for s, n in seq["scans"]} == {s: n for s, n, _ in par["scans"]},
        "pics": {s for s, _ in seq["pics"]} == {s for s, _, _ in par["pics"]},
        "bursts": sorted(seq["bursts"]) == sorted(par["bursts"]),
    }
    for k, ok in match.items():
        add_log(f"Vérification {k} : {'identique' if ok else 'DIFFÉRENT'}")

    spark_info = {
        "master": f"local[{workers}]" if workers else "local[*]",
        "workers_requested": workers if workers else "auto (tous les cœurs)",
        "parallelism": None,
        "source": path,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return seq, t_seq, par, t_par, spark_info, match


# =============================================================
# 10. PLOTLY DARK LAYOUT + HELPERS
# =============================================================
DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
)


def fig_to_png(fig):
    """Convertit une figure Plotly en PNG bytes (nécessite kaleido==0.2.1)."""
    try:
        return fig.to_image(format="png", scale=2, width=1200, height=650)
    except Exception as e:
        add_log(f"Export PNG échoué : {e}")
        return None


def hbar(x, y, colorscale, textvals, textcolor, title, xtitle, right=80, factor=1.15, height=None):
    x, y = list(x), list(y)
    fig = go.Figure(data=[go.Bar(
        x=x, y=y, orientation="h",
        marker=dict(color=x, colorscale=colorscale, line=dict(color="#0a0e1a", width=0)),
        text=list(textvals), textposition="outside",
        textfont=dict(size=11, color=textcolor, family="JetBrains Mono"),
        cliponaxis=False,
    )])
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(text=title, font=dict(size=13, color="#f1f5f9"), pad=dict(b=15)) if title else None,
        height=height or max(340, len(x) * 38 + 120),
        xaxis=dict(title=xtitle, gridcolor="#1e293b", zeroline=False,
                   range=[0, max(max(x), 1) * factor]),
        yaxis=dict(title="", autorange="reversed", color="#cbd5e1"),
        margin=dict(l=20, r=right, t=70 if title else 30, b=40),
    )
    return fig


def workers_info(r, speedup, gain_debit):
    seq, par = r["seq"], r["par"]
    return {
        "source": r["source_label"],
        "n_workers": r["n_workers"],
        "spark_master": st.session_state.spark_info.get("master", "N/A"),
        "t_seq_s": round(r["t_seq"], 3),
        "t_par_s": round(r["t_par"], 3),
        "speedup": round(speedup, 3),
        "gain_debit_pct": round(gain_debit, 2),
        "seq_paquets": seq["paquets"],
        "par_paquets": par["paquets"],
        "seq_debit_pkt_s": round(seq["debit_paquets_s"], 1),
        "par_debit_pkt_s": round(par["debit_paquets_s"], 1),
        "total_bytes": par["bytes"],
        "nb_scans": len(par["scans"]),
        "nb_pics": len(par["pics"]),
        "nb_bursts": len(par["bursts"]),
        "concordance": r.get("match"),
        "timestamp": st.session_state.spark_info.get("timestamp", "N/A"),
        "python_version": sys.version.split()[0],
    }


def build_zip(r, speedup, gain_debit):
    par = r["par"]
    zip_buf = io.BytesIO()
    n_png = n_csv = n_log = 0
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, fig in st.session_state.figures.items():
            png = fig_to_png(fig)
            if png:
                z.writestr(f"graphiques/{name}.png", png)
                n_png += 1
        if par["scans"]:
            z.writestr("resultats/scans.csv", pd.DataFrame(
                par["scans"], columns=["IP Source", "Destinations", "Paquets"]).to_csv(index=False))
            n_csv += 1
        if par["pics"]:
            z.writestr("resultats/pics.csv", pd.DataFrame(
                par["pics"], columns=["IP Source", "Bytes", "Paquets"]).to_csv(index=False))
            n_csv += 1
        if par["bursts"]:
            z.writestr("resultats/rafales.csv", pd.DataFrame(
                par["bursts"], columns=["IP Source", "Paquets/10s"]).to_csv(index=False))
            n_csv += 1
        if st.session_state.logs:
            z.writestr("logs/spark_logs.txt", "\n".join(st.session_state.logs))
            n_log += 1
        z.writestr("logs/workers_info.json",
                   json.dumps(workers_info(r, speedup, gain_debit), indent=2, ensure_ascii=False))
        n_log += 1
    return zip_buf.getvalue(), n_png, n_csv, n_log


# =============================================================
# 11. AFFICHAGE PRINCIPAL
# =============================================================
if run_btn and not data_path:
    st.warning("Aucune source de données : chargez un CSV ou cochez le dataset de démonstration.")

if data_path and run_btn:
    st.session_state.logs = []
    st.session_state.figures = {}
    st.session_state.zip_data = None
    st.markdown(f"""
    <div class="net-strip">
        <div><span class="dot"></span><span class="label">SOURCE :</span>
             <span class="val"> {source_label}</span></div>
        <div><span class="label">MODE :</span>
             <span class="val"> Parallèle Spark ({n_workers})</span></div>
        <div><span class="label">STATUS :</span>
             <span class="val" style="color:#22c55e;">TRAITEMENT</span></div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Analyse en cours — PySpark démarre les workers..."):
        try:
            seq, t_seq, par, t_par, spark_info, match = run_analysis(
                data_path, seuil_scan, seuil_pic_mo, seuil_burst, n_workers
            )
            st.session_state.results = {
                "seq": seq, "t_seq": t_seq, "par": par, "t_par": t_par,
                "source_label": source_label, "n_workers": n_workers, "match": match,
            }
            st.session_state.spark_info = spark_info
        except Exception as e:
            add_log(f"ERREUR : {e}")
            st.session_state.results = None
            st.markdown(f'<div class="warning-box">Erreur : {e}</div>', unsafe_allow_html=True)
            st.exception(e)

# Affichage persistant
if st.session_state.results is not None:
    r = st.session_state.results
    seq, t_seq, par, t_par = r["seq"], r["t_seq"], r["par"], r["t_par"]
    source_label = r["source_label"]
    n_workers = r["n_workers"]
    match = r.get("match", {})

    speedup = t_seq / t_par if t_par > 0 else 0
    gain_debit = (par["debit_paquets_s"] / seq["debit_paquets_s"] - 1) * 100 if seq["debit_paquets_s"] else 0
    gain_temps = (1 - t_par / t_seq) * 100 if t_seq else 0
    total_anomalies = len(par["scans"]) + len(par["pics"]) + len(par["bursts"])
    total_bytes = par["bytes"] or 0
    n_match = sum(bool(v) for v in match.values())
    match_pct = round(100 * n_match / len(match)) if match else 0
    mismatches = [k for k, v in match.items() if not v]

    # =========================================================
    # KPI
    # =========================================================
    st.markdown('<div class="section-title"><span class="section-num">02</span> Indicateurs d\'évaluation</div>',
                unsafe_allow_html=True)

    precision_note = "identique aux 2 modes" if not mismatches else "écart : " + ", ".join(mismatches)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-item info">
            <div class="kpi-icon">
                <svg viewBox="0 0 24 24"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>
            </div>
            <div class="kpi-label">Paquets / seconde</div>
            <div class="kpi-value">{par['debit_paquets_s']:,.0f}<span class="kpi-unit">pkt/s</span></div>
            <div class="kpi-delta">{gain_debit:+.0f}% vs séquentiel</div>
        </div>
        <div class="kpi-item ok">
            <div class="kpi-icon">
                <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg>
            </div>
            <div class="kpi-label">Temps de traitement</div>
            <div class="kpi-value">{t_par:.2f}<span class="kpi-unit">s</span></div>
            <div class="kpi-delta">séquentiel : {t_seq:.2f} s</div>
        </div>
        <div class="kpi-item info">
            <div class="kpi-icon">
                <svg viewBox="0 0 24 24"><path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><path d="M22 4L12 14.01l-3-3"/></svg>
            </div>
            <div class="kpi-label">Concordance détection</div>
            <div class="kpi-value">{match_pct}<span class="kpi-unit">%</span></div>
            <div class="kpi-delta">{precision_note}</div>
        </div>
        <div class="kpi-item warn">
            <div class="kpi-icon">
                <svg viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="M7 14l4-4 4 4 5-5"/></svg>
            </div>
            <div class="kpi-label">Scalabilité</div>
            <div class="kpi-value">{speedup:.2f}<span class="kpi-unit">×</span></div>
            <div class="kpi-delta">accélération parallèle</div>
        </div>
        <div class="kpi-item danger">
            <div class="kpi-icon">
                <svg viewBox="0 0 24 24"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>
            </div>
            <div class="kpi-label">Anomalies</div>
            <div class="kpi-value">{total_anomalies}<span class="kpi-unit">détectées</span></div>
            <div class="kpi-delta">scans + pics + rafales</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Paquets traités", f"{par['paquets']:,}")
    m2.metric("Volume total", f"{total_bytes / 1024 / 1024:.1f} Mo" if par["bytes"] is not None else "Indisponible")
    m3.metric("Temps séquentiel", f"{t_seq:.2f} s")
    m4.metric("Speedup", f"{speedup:.2f}×", delta=f"{-gain_temps:+.0f}% temps", delta_color="inverse")

    # =========================================================
    # SÉQUENTIEL VS PARALLÈLE
    # =========================================================
    st.markdown('<div class="section-title"><span class="section-num">03</span> Étude expérimentale — Séquentiel vs Parallèle</div>',
                unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_time = go.Figure()
        fig_time.add_trace(go.Bar(
            x=["Séquentiel", "Parallèle"], y=[t_seq, t_par],
            marker=dict(color=["#475569", "#3b82f6"], line=dict(color="#0a0e1a", width=0)),
            text=[f"{t_seq:.2f} s", f"{t_par:.2f} s"], textposition="outside",
            textfont=dict(size=13, color="#f1f5f9", family="JetBrains Mono"),
        ))
        fig_time.update_layout(
            **DARK_LAYOUT,
            title=dict(text="Temps de traitement", font=dict(size=13, color="#f1f5f9"), pad=dict(b=20)),
            height=380,
            yaxis=dict(title="Temps (s)", gridcolor="#1e293b", zeroline=False),
            xaxis=dict(title="", color="#94a3b8"),
            showlegend=False,
            margin=dict(l=20, r=30, t=80, b=40),
        )
        st.plotly_chart(fig_time, use_container_width=True)
        st.session_state.figures["01_temps_traitement"] = fig_time

    with col_b:
        fig_debit = go.Figure()
        fig_debit.add_trace(go.Bar(
            x=["Séquentiel", "Parallèle"], y=[seq["debit_paquets_s"], par["debit_paquets_s"]],
            marker=dict(color=["#475569", "#22c55e"], line=dict(color="#0a0e1a", width=0)),
            text=[f"{seq['debit_paquets_s']:,.0f}", f"{par['debit_paquets_s']:,.0f}"], textposition="outside",
            textfont=dict(size=13, color="#f1f5f9", family="JetBrains Mono"),
        ))
        fig_debit.update_layout(
            **DARK_LAYOUT,
            title=dict(text="Débit de traitement", font=dict(size=13, color="#f1f5f9"), pad=dict(b=20)),
            height=380,
            yaxis=dict(title="Paquets / seconde", gridcolor="#1e293b", zeroline=False),
            xaxis=dict(title="", color="#94a3b8"),
            showlegend=False,
            margin=dict(l=20, r=30, t=80, b=40),
        )
        st.plotly_chart(fig_debit, use_container_width=True)
        st.session_state.figures["02_debit_traitement"] = fig_debit

    st.markdown(f"""
    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;
                padding:1.2rem 1.5rem;display:flex;justify-content:space-around;
                align-items:center;margin-top:0.5rem;flex-wrap:wrap;gap:1rem;">
        <div style="text-align:center;">
            <div style="color:#64748b;font-size:0.72rem;text-transform:uppercase;
                        letter-spacing:0.08em;font-weight:500;font-family:'JetBrains Mono',monospace;">Gain de vitesse</div>
            <div style="color:#3b82f6;font-size:1.7rem;font-weight:700;
                        margin-top:0.3rem;font-family:'JetBrains Mono',monospace;">{speedup:.2f}×</div>
        </div>
        <div style="width:1px;height:50px;background:#1e293b;"></div>
        <div style="text-align:center;">
            <div style="color:#64748b;font-size:0.72rem;text-transform:uppercase;
                        letter-spacing:0.08em;font-weight:500;font-family:'JetBrains Mono',monospace;">Gain de débit</div>
            <div style="color:#22c55e;font-size:1.7rem;font-weight:700;
                        margin-top:0.3rem;font-family:'JetBrains Mono',monospace;">{gain_debit:+.0f}%</div>
        </div>
        <div style="width:1px;height:50px;background:#1e293b;"></div>
        <div style="text-align:center;">
            <div style="color:#64748b;font-size:0.72rem;text-transform:uppercase;
                        letter-spacing:0.08em;font-weight:500;font-family:'JetBrains Mono',monospace;">Temps économisé</div>
            <div style="color:#8b5cf6;font-size:1.7rem;font-weight:700;
                        margin-top:0.3rem;font-family:'JetBrains Mono',monospace;">{t_seq - t_par:.2f} s</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =========================================================
    # PROTOCOLES
    # =========================================================
    st.markdown('<div class="section-title"><span class="section-num">04</span> Analyse réseau — Protocoles et flux</div>',
                unsafe_allow_html=True)

    proto_df = pd.DataFrame(par["protos"], columns=["Protocol", "Paquets", "Bytes"])
    proto_df["Bytes"] = pd.to_numeric(proto_df["Bytes"], errors="coerce").fillna(0)   # None -> 0
    proto_df["Volume_Mo"] = (proto_df["Bytes"] / 1024 / 1024).round(2)
    proto_df = proto_df.sort_values("Paquets", ascending=False).head(10)

    if proto_df.empty:
        st.markdown('<div class="info-box">Aucun protocole détecté dans ce fichier.</div>', unsafe_allow_html=True)
    else:
        col_l, col_r = st.columns([1, 1])
        with col_l:
            fig_pie = go.Figure(data=[go.Pie(
                labels=proto_df["Protocol"], values=proto_df["Paquets"], hole=0.6,
                marker=dict(
                    colors=["#3b82f6", "#8b5cf6", "#06b6d4", "#22c55e", "#f59e0b",
                            "#ef4444", "#ec4899", "#14b8a6", "#a855f7", "#eab308"][:len(proto_df)],
                    line=dict(color="#0a0e1a", width=2),
                ),
                textinfo="none",
                hovertemplate="<b>%{label}</b><br>Paquets : %{value:,}<br>Part : %{percent}<extra></extra>",
                showlegend=True,
            )])
            fig_pie.update_layout(
                **DARK_LAYOUT,
                title=dict(text="Répartition des paquets par protocole",
                           font=dict(size=13, color="#f1f5f9"), pad=dict(b=15)),
                height=440, showlegend=True,
                legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02,
                            font=dict(size=11, color="#cbd5e1", family="JetBrains Mono"),
                            bgcolor="rgba(15,23,42,0.6)", bordercolor="#1e293b", borderwidth=1),
                margin=dict(l=20, r=20, t=70, b=30),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            st.session_state.figures["03_protocoles_pie"] = fig_pie

        with col_r:
            if proto_df["Volume_Mo"].sum() > 0:
                fig_vol = hbar(
                    proto_df["Volume_Mo"], proto_df["Protocol"],
                    [[0, "#1e3a8a"], [0.5, "#3b82f6"], [1, "#60a5fa"]],
                    proto_df["Volume_Mo"].apply(lambda v: f"{v:.1f} Mo"), "#cbd5e1",
                    "Volume par protocole", "Volume (Mo)", right=80, factor=1.25, height=440)
                st.plotly_chart(fig_vol, use_container_width=True)
                st.session_state.figures["04_protocoles_volume"] = fig_vol
            else:
                st.markdown('<div class="info-box">Volume en octets indisponible pour ce fichier.</div>',
                            unsafe_allow_html=True)

    # =========================================================
    # ANOMALIES
    # =========================================================
    st.markdown('<div class="section-title"><span class="section-num">05</span> Comportements anormaux détectés</div>',
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        f"Scans de ports  ·  {len(par['scans'])}",
        f"Pics de trafic  ·  {len(par['pics'])}",
        f"Rafales suspectes  ·  {len(par['bursts'])}",
    ])

    with tab1:
        if par["scans"]:
            scan_df = pd.DataFrame(par["scans"], columns=["IP Source", "Destinations distinctes", "Paquets émis"])
            top = scan_df.head(15)
            fig_scan = hbar(top["Destinations distinctes"], top["IP Source"],
                            [[0, "#7f1d1d"], [0.5, "#ef4444"], [1, "#fca5a5"]],
                            top["Destinations distinctes"], "#fca5a5",
                            "IPs suspectes — destinations contactées", "Destinations distinctes", right=60)
            st.plotly_chart(fig_scan, use_container_width=True)
            st.session_state.figures["05_scans_ports"] = fig_scan
            with st.expander("Voir le tableau complet"):
                st.dataframe(scan_df, use_container_width=True)
        else:
            st.markdown('<div class="info-box">Aucun scan détecté avec ce seuil.</div>', unsafe_allow_html=True)

    with tab2:
        if par["pics"]:
            pic_df = pd.DataFrame(par["pics"], columns=["IP Source", "Bytes", "Paquets"])
            pic_df["Volume (Mo)"] = (pic_df["Bytes"] / 1024 / 1024).round(2)
            pic_df = pic_df.sort_values("Volume (Mo)", ascending=False).head(15)
            fig_pic = hbar(pic_df["Volume (Mo)"], pic_df["IP Source"],
                           [[0, "#78350f"], [0.5, "#f59e0b"], [1, "#fcd34d"]],
                           pic_df["Volume (Mo)"].apply(lambda v: f"{v:.1f} Mo"), "#fcd34d",
                           "IPs à fort volume de trafic", "Volume (Mo)", right=80, factor=1.2)
            st.plotly_chart(fig_pic, use_container_width=True)
            st.session_state.figures["06_pics_trafic"] = fig_pic
            with st.expander("Voir le tableau complet"):
                st.dataframe(pic_df, use_container_width=True)
        else:
            st.markdown('<div class="info-box">Aucun pic détecté avec ce seuil.</div>', unsafe_allow_html=True)

    with tab3:
        if par["bursts"]:
            burst_df = pd.DataFrame(par["bursts"], columns=["IP Source", "Paquets / 10 s"])
            top = burst_df.head(15)
            fig_burst = hbar(top["Paquets / 10 s"], top["IP Source"],
                             [[0, "#4c1d95"], [0.5, "#8b5cf6"], [1, "#c4b5fd"]],
                             top["Paquets / 10 s"], "#c4b5fd",
                             "IPs émettant des rafales de paquets", "Paquets / 10 s", right=60)
            st.plotly_chart(fig_burst, use_container_width=True)
            st.session_state.figures["07_rafales"] = fig_burst
            with st.expander("Voir le tableau complet"):
                st.dataframe(burst_df, use_container_width=True)
        else:
            st.markdown('<div class="info-box">Aucune rafale détectée avec ce seuil.</div>', unsafe_allow_html=True)

    # =========================================================
    # TOP TALKERS
    # =========================================================
    st.markdown('<div class="section-title"><span class="section-num">06</span> Top 10 — IPs les plus actives</div>',
                unsafe_allow_html=True)

    talkers_df = pd.DataFrame(par["top_talkers"], columns=["IP Source", "Paquets"]).sort_values(
        "Paquets", ascending=False)
    if talkers_df.empty:
        st.markdown('<div class="info-box">Aucune adresse source détectée.</div>', unsafe_allow_html=True)
    else:
        fig_talk = hbar(talkers_df["Paquets"], talkers_df["IP Source"],
                        [[0, "#134e4a"], [0.5, "#14b8a6"], [1, "#5eead4"]],
                        talkers_df["Paquets"].apply(lambda v: f"{v:,}"), "#5eead4",
                        None, "Nombre de paquets", right=80, height=440)
        st.plotly_chart(fig_talk, use_container_width=True)
        st.session_state.figures["08_top_talkers"] = fig_talk

    # =========================================================
    # TÉLÉCHARGEMENTS (ZIP construit seulement à la demande)
    # =========================================================
    st.markdown('<div class="section-title"><span class="section-num">07</span> Téléchargements</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="export-panel">
        <h3>Télécharger tous les résultats</h3>
        <p>
            Un seul fichier ZIP contenant tous les graphiques PNG, les résultats CSV
            (scans, pics, rafales) et les logs d'exécution Spark.
        </p>
        <div class="export-list">
            graphiques/ · 01_temps_traitement.png · 02_debit_traitement.png<br>
            graphiques/ · 03_protocoles_pie.png · 04_protocoles_volume.png<br>
            graphiques/ · 05_scans_ports.png · 06_pics_trafic.png · 07_rafales.png<br>
            graphiques/ · 08_top_talkers.png<br>
            resultats/ · scans.csv · pics.csv · rafales.csv<br>
            logs/ · spark_logs.txt · workers_info.json
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        if st.button("Préparer le ZIP (export des graphiques)", use_container_width=True, key="prep_zip"):
            with st.spinner("Export des graphiques..."):
                st.session_state.zip_data = build_zip(r, speedup, gain_debit)
        if st.session_state.zip_data:
            data, n_png, n_csv, n_log = st.session_state.zip_data
            st.download_button(
                label=f"Télécharger le ZIP — {n_png} PNG · {n_csv} CSV · {n_log} logs",
                data=data,
                file_name=f"analyse_reseau_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                mime="application/zip",
                use_container_width=True,
                key="dl_all_zip",
            )
            if n_png == 0:
                st.warning("Aucun PNG exporté : installez kaleido avec  pip install kaleido==0.2.1")
    with col_dl2:
        log_text = "\n".join(st.session_state.logs) if st.session_state.logs else "Aucun log."
        st.download_button(
            label="Télécharger les logs Spark (.txt)",
            data=log_text.encode("utf-8"),
            file_name=f"spark_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
            key="dl_logs_txt",
        )

    with st.expander("Afficher les logs d'exécution Spark"):
        if st.session_state.logs:
            st.code("\n".join(st.session_state.logs), language="log")
        else:
            st.info("Aucun log pour le moment.")

    with st.expander("Afficher les informations workers Spark"):
        st.json(workers_info(r, speedup, gain_debit))

    st.markdown("""
    <div style="text-align:center;color:#475569;font-size:0.75rem;
                font-family:'JetBrains Mono',monospace;margin-top:3rem;
                padding-top:1.5rem;border-top:1px solid #1e293b;">
        Analyse Parallèle du Trafic Réseau — Apache Spark 3.5.3 · PySpark · MLlib
    </div>
    """, unsafe_allow_html=True)

# =============================================================
# 12. ÉTAT INITIAL
# =============================================================
elif data_path and st.session_state.results is None:
    st.markdown(f"""
    <div class="net-strip">
        <div><span class="dot"></span><span class="label">SOURCE :</span>
             <span class="val"> {source_label}</span></div>
        <div><span class="label">STATUS :</span>
             <span class="val" style="color:#f59e0b;">EN ATTENTE</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title"><span class="section-num">08</span> Aperçu du dataset</div>',
                unsafe_allow_html=True)

    try:
        _, _delim = read_header(data_path)
        df_preview = pd.read_csv(data_path, nrows=20, sep=_delim, on_bad_lines="skip")
        st.dataframe(df_preview, use_container_width=True)
        n_total = count_rows(data_path, os.path.getmtime(data_path))
        st.markdown(f"""
        <div style="color:#64748b;font-size:0.82rem;margin-top:0.5rem;
                    font-family:'JetBrains Mono',monospace;">
            {n_total:,} paquets au total — 20 premières lignes affichées
        </div>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Aperçu impossible : {e}")

    st.markdown("""
    <div class="info-box" style="margin-top:1.5rem;">
        Cliquez sur <strong>LANCER L'ANALYSE</strong> dans la barre latérale
        pour démarrer le traitement séquentiel et parallèle.
    </div>
    """, unsafe_allow_html=True)

elif not data_path:
    st.markdown("""
    <div class="info-box">
        Chargez un fichier CSV dans la barre latérale, ou cochez
        « Utiliser le dataset de démonstration » pour commencer.
    </div>
    """, unsafe_allow_html=True)