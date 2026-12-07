from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from gui_inference import TARGET_LABELS, TARGET_UNITS, infer_generator_defaults, load_prediction_artifact, make_prediction  # noqa: E402

st.set_page_config(
    page_title="MOHO Graph Lab | Mélytanulás projekt",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A visszafogott színpaletta és a kártyák a projekt egyetemi bemutatásához készültek.
st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
      .stApp { background: #f5f7fb; }
      [data-testid="stHeader"] { background: rgba(245,247,251,.88); }
      [data-testid="stSidebar"] { background: #101a2c; }
      [data-testid="stSidebar"] * { color: #edf3ff !important; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #aab8ce !important; }
      .hero { background: linear-gradient(115deg,#101a2c 0%,#1b3151 65%,#23486b 100%); padding: 1.8rem 2rem; border-radius: 18px; color: white; margin: .25rem 0 1.35rem 0; box-shadow: 0 12px 30px rgba(17,34,58,.13); }
      .hero-kicker { color: #99c4e7; font-size: .75rem; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; }
      .hero h1 { color: white; font-family: 'Segoe UI', Arial, sans-serif; font-size: 2.0rem; margin: .35rem 0 .45rem 0; letter-spacing: -.035em; }
      .hero p { color: #d2deee; max-width: 800px; margin: 0; font-size: .98rem; }
      .section-title { font-family: 'Segoe UI',Arial,sans-serif; font-weight: 800; color: #14243a; letter-spacing: -.025em; font-size: 1.32rem; margin: .25rem 0 .2rem 0; }
      .section-sub { color: #65748b; font-size: .88rem; margin-bottom: .9rem; }
      .metric-card { background: white; border: 1px solid #e3e9f2; border-radius: 14px; padding: 1rem 1.1rem; min-height: 112px; box-shadow: 0 3px 12px rgba(22,41,68,.035); }
      .metric-label { color: #77869b; font-size: .76rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; }
      .metric-value { color: #13243a; font-family: 'Segoe UI',Arial,sans-serif; font-size: 1.75rem; font-weight: 800; margin-top: .28rem; }
      .metric-note { color: #8390a2; font-size: .75rem; margin-top: .1rem; }
      .soft-card { background: #fff; border: 1px solid #e4eaf2; border-radius: 14px; padding: 1.1rem 1.2rem; }
      .callout { background: #eef5fb; border-left: 4px solid #3978a8; padding: .85rem 1rem; border-radius: 8px; color: #314a63; font-size: .9rem; }
      .warn { background: #fff6e9; border-left: 4px solid #d99836; padding: .85rem 1rem; border-radius: 8px; color: #694a1e; font-size: .9rem; }
      .step { background: white; border: 1px solid #e4eaf2; border-radius: 12px; padding: .8rem; min-height: 112px; }
      .step-num { color: #3978a8; font-size: .72rem; font-weight: 800; letter-spacing: .12em; }
      .step-title { color: #172942; font-weight: 700; margin: .25rem 0; }
      .step-text { color: #697a90; font-size: .8rem; }
      div[data-testid="stTabs"] button { font-weight: 650; }
      .stButton button[kind="primary"] { background: #1d567f; border: 0; border-radius: 9px; font-weight: 700; }
      .stButton button[kind="primary"]:hover { background: #164367; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

FAMILY_LABELS = {"ER": "ER – Erdős–Rényi", "BA": "BA – Barabási–Albert", "MBA": "MBA"}
ARCH_LABELS = {
    "RandomForest": "Random Forest",
    "CompactMLP": "CompactMLP",
    "DeepMLP": "DeepMLP",
    "CompactMLP_tuned": "CompactMLP – hangolt",
    "Származtatott": "Származtatott a redukciós arányból",
}
PLOT_TEMPLATE = "plotly_white"
PLOT_FONT = "Segoe UI, Arial, sans-serif"


@st.cache_data(show_spinner=False)
def load_csv(path: str, sep: str = ";", decimal: str = ",") -> pd.DataFrame:
    file_path = ROOT / path
    if not file_path.exists():
        raise FileNotFoundError(f"Hiányzó projektfájl: {file_path}")
    return pd.read_csv(file_path, sep=sep, decimal=decimal, encoding="utf-8-sig")


@st.cache_resource(show_spinner=False)
def load_cached_predictor(relative_path: str):
    return load_prediction_artifact(ROOT / relative_path)


def run_prediction(family: str, vertices: int, edges: int, m_value: float, full_amount: float, architectures: list[str] | None, split_strategy: str) -> pd.DataFrame:
    return make_prediction(ROOT, family, vertices, edges, m_value, full_amount, architectures, predictor_loader=load_cached_predictor, split_strategy=split_strategy)


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


try:
    dataset = load_csv("data/processed/modeling_dataset.csv")
    metrics = load_csv("results/model_metrics.csv")
    predictions = load_csv("results/test_predictions.csv")
except Exception as exc:  # A felület használható hibaüzenetet ad hiányos projektmappa esetén.
    st.error(f"A projekt adatai nem tölthetők be. Ellenőrizd, hogy az alkalmazást a teljes projektmappából indítottad. Részletek: {exc}")
    st.stop()

st.sidebar.markdown("# ◈ MOHO Graph Lab")
st.sidebar.markdown("Mélytanulás projekt · gazdasági gráfok")
st.sidebar.divider()
st.sidebar.markdown("**Projektadatok**")
st.sidebar.caption("4 014 mérési rekord · ER / BA / MBA")
st.sidebar.caption("Random Forest · CompactMLP · DeepMLP")
st.sidebar.divider()
st.sidebar.markdown("**Fontos megjegyzés**")
st.sidebar.caption("A becslés aggregált paraméterekből készül. Nem helyettesíti a MOHO algoritmus tényleges futtatását egy konkrét gráféllistán.")
st.sidebar.markdown(" ")
st.sidebar.caption("Helyi alkalmazás · Streamlit")

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">DEEP LEARNING · ECONOMIC NETWORKS</div>
      <h1>MOHO Graph Lab</h1>
      <p>Interaktív felület a gazdasági gráfok körmentesítési eredményeinek becsléséhez, az adathalmaz feltárásához és a tanított modellek összehasonlításához.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, predict_tab, data_tab, eval_tab, guide_tab = st.tabs([
    "Áttekintés", "MOHO-becslés", "Adathalmaz", "Modellértékelés", "Használati útmutató"
])

with overview_tab:
    section_heading("A projekt egy képernyőn", "A felület az előre elkészített modellartefaktumokat és az előállított mérési riportokat jeleníti meg.")
    family_counts = dataset["Model"].value_counts()
    random_metrics = metrics[metrics["Split"] == "random_stratified"].copy()
    selected = random_metrics[random_metrics["Selected_By_Validation"].astype(str).str.lower().isin(["true", "1"])]
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Érvényes rekord", f"{len(dataset):,}".replace(",", " "), "tisztított modellezési adathalmaz")
    with c2: metric_card("Gráfcsalád", "3", "ER · BA · MBA")
    with c3: metric_card("Előrejelzési cél", "4", "külön regressziós feladat")
    with c4: metric_card("Összehasonlított modell", "3", "Random Forest és két MLP")

    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.markdown("#### Rekordok gráfcsaládonként")
        fam_df = family_counts.rename_axis("Gráfcsalád").reset_index(name="Rekord")
        fig = px.pie(fam_df, names="Gráfcsalád", values="Rekord", hole=.62, template=PLOT_TEMPLATE)
        fig.update_traces(textposition="inside", textinfo="label+percent", marker=dict(line=dict(color="white", width=3)))
        fig.update_layout(height=320, margin=dict(l=8,r=8,t=14,b=8), font=dict(family=PLOT_FONT), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Validation alapján kiválasztott modellek")
        selected_show = selected[["Target", "Architecture", "MAE", "R2"]].copy()
        selected_show["Célváltozó"] = selected_show["Target"].map(TARGET_LABELS)
        selected_show["Kiválasztott modell"] = selected_show["Architecture"].map(ARCH_LABELS)
        selected_show = selected_show[["Célváltozó", "Kiválasztott modell", "MAE", "R2"]]
        selected_show["MAE"] = selected_show["MAE"].map(lambda x: f"{x:,.3f}".replace(",", " "))
        selected_show["R²"] = selected_show.pop("R2").map(lambda x: f"{x:.5f}")
        st.dataframe(selected_show, hide_index=True, use_container_width=True)
        st.markdown('<div class="callout">A véletlen tesztfelosztásban a Random Forest lett a validation alapján kiválasztott modell mind a négy célváltozóra. Az ismeretlen feltételcsoportokon külön értékelés szerepel.</div>', unsafe_allow_html=True)

    st.markdown("#### A rendszer működési folyamata")
    steps = st.columns(4)
    step_data = [
        ("01", "Bemeneti paraméterek", "Gráfcsalád, csúcsszám, élszám, M és FullAmount."),
        ("02", "Feature engineering", "Kilenc, MOHO előtti aggregált jellemző előállítása."),
        ("03", "Modellbecslés", "A bemeneti feltételhez validált modell futtatása."),
        ("04", "Eredmények", "Négy becslés és modell-összehasonlítás megjelenítése."),
    ]
    for col, (num, title, desc) in zip(steps, step_data):
        with col:
            st.markdown(f'<div class="step"><div class="step-num">{num}</div><div class="step-title">{title}</div><div class="step-text">{desc}</div></div>', unsafe_allow_html=True)

with predict_tab:
    section_heading("MOHO-eredmények becslése", "Add meg a gráfgenerálás paramétereit, majd futtasd a már betanított modelleket.")
    left, right = st.columns([.95, 1.35], gap="large")
    with left:
        with st.container(border=True):
            family = st.selectbox("Gráfcsalád", ["ER", "BA", "MBA"], format_func=lambda x: FAMILY_LABELS[x])
            family_data = dataset[dataset["Model"] == family]
            vertices = st.number_input(
                "Csúcsok száma (Vertices)", min_value=2, max_value=10000,
                value=int(family_data["Vertices"].min()), step=100,
            )
            m_options = sorted(family_data["M parameter"].astype(int).unique().tolist())
            m_value = st.selectbox("Generátorparaméter (M)", m_options, index=0, key=f"m_value_{family}")
            try:
                auto_edges, typical_edge_value = infer_generator_defaults(ROOT, family, int(vertices), int(m_value))
                generator_inputs_valid = True
            except Exception as config_error:
                auto_edges = max(1, int(vertices * int(m_value)))
                typical_edge_value = float(family_data["MeanEdgeValue"].median())
                generator_inputs_valid = False
                st.warning(str(config_error))
            max_edges = int(vertices * (vertices - 1))
            manual_edges = st.checkbox(
                "Élszám kézi felülírása (haladó)", value=False,
                help="Normál használatban az élszámot a gráfcsalád, a csúcsszám és az M paraméter alapján becsüljük az eredeti generálási adatokból.",
            )
            edges = st.number_input(
                "Kezdeti élek száma (Edges)", min_value=0, max_value=max_edges,
                value=min(auto_edges, max_edges), step=max(1, auto_edges // 100),
                disabled=not manual_edges,
                key=f"edges_{family}_{int(vertices)}_{int(m_value)}_{int(manual_edges)}",
            )
            default_full_amount = float(edges) * typical_edge_value
            full_amount = st.number_input(
                "Kezdeti összérték (FullAmount)", min_value=0.01,
                max_value=1_000_000_000_000.0, value=max(0.01, default_full_amount),
                step=max(100.0, round(default_full_amount / 100.0, -2)), format="%.2f",
                key=f"full_amount_{family}_{int(vertices)}_{int(m_value)}_{int(edges)}",
                help=f"Alapérték: {typical_edge_value:.2f} átlagos érték/él × {int(edges)} él. A kézi értéknek az eredeti adatokban mért tartományba kell esnie.",
            )
            st.caption("Az Edges alapértéke automatikusan illeszkedik a kiválasztott gráfgenerátorhoz. A FullAmount alapértéke az eredeti adatok medián átlagos élértékéből készül.")
            prediction_scenario = st.radio(
                "Milyen előrejelzésre használod?",
                ["Automatikus (ajánlott)", "Új paraméterkombináció", "Ismert feltétel új gráfpéldánya"],
                horizontal=True,
                help="Az automatikus mód a gráfcsalád, V, M, E és FullAmount alapján választ megfelelő értékelési protokollt.",
            )
            split_strategy = {
                "Automatikus (ajánlott)": "auto",
                "Új paraméterkombináció": "unseen_condition",
                "Ismert feltétel új gráfpéldánya": "random_stratified",
            }[prediction_scenario]
            show_experimental = st.checkbox(
                "Az összes modell összehasonlítása (kutatási célra)",
                value=False,
                help="A kiválasztott modell mellett a többi architektúrát is megjeleníti. Azok eredményei kísérletiek.",
            )
            architectures = (
                ["RandomForest", "CompactMLP", "DeepMLP", "CompactMLP_tuned"]
                if show_experimental else None
            )
            if not show_experimental:
                st.caption("Alapértelmezés: automatikusan a bemeneti feltételekhez illeszkedő validációs protokoll nyertese fut.")
            predict_clicked = st.button("Becslés indítása", type="primary", use_container_width=True, disabled=not generator_inputs_valid)
        density = edges / (vertices * (vertices - 1)) * 100.0
        st.caption(f"Számított irányított sűrűség: **{density:.5f}%** · Átlagos élérték: **{full_amount / max(edges, 1):,.3f}**".replace(",", " "))
    with right:
        st.markdown("#### Becsült MOHO-kimenetek")
        if predict_clicked:
            if architectures == []:
                st.warning("Válassz ki legalább egy modellt.")
            else:
                try:
                    result_df = run_prediction(family, int(vertices), int(edges), float(m_value), float(full_amount), architectures, split_strategy)
                    if result_df.empty:
                        st.error("A kiválasztott modellartefaktumok nem találhatók a results/models mappában.")
                    else:
                        st.session_state["last_prediction"] = result_df
                        st.session_state["last_parameters"] = (family, int(vertices), int(edges), float(m_value), float(full_amount))
                except Exception as exc:
                    st.error(f"A becslés nem sikerült: {exc}")
        if show_experimental and predict_clicked:
            st.warning("Kísérleti összehasonlítás: a kiválasztott architektúra a validációs eredmények alapján ajánlott; a többi modell eredménye csak összehasonlításra szolgál.")
        if "last_prediction" in st.session_state:
            result_df = st.session_state["last_prediction"].copy()
            result_df["Modell"] = result_df["Modell"].map(ARCH_LABELS).fillna(result_df["Modell"])
            p_family, p_vertices, p_edges, p_m, p_amount = st.session_state["last_parameters"]
            st.caption(f"Utolsó futtatás: {FAMILY_LABELS[p_family]} · V={p_vertices:,} · E={p_edges:,} · M={p_m:g} · felosztás: {result_df['Felosztás'].iloc[0]}".replace(",", " "))
            for target in TARGET_LABELS:
                subset = result_df[result_df["target"] == target]
                if subset.empty:
                    continue
                with st.container(border=True):
                    st.markdown(f"**{TARGET_LABELS[target]}**")
                    cols = st.columns(len(subset))
                    for col, (_, row) in zip(cols, subset.iterrows()):
                        with col:
                            val = f"{row['Becslés']:,.2f}".replace(",", " ")
                            st.metric(row["Modell"], f"{val} {row['Mértékegység']}")
            export = result_df[["Célváltozó", "Modell", "Becslés", "Mértékegység", "Kiválasztás", "Felosztás"]].to_csv(index=False).encode("utf-8-sig")
            st.download_button("Eredmények letöltése CSV-ben", export, file_name="moho_becslesek.csv", mime="text/csv")
        else:
            st.markdown('<div class="callout">A becsléshez válaszd ki a gráfcsaládot, töltsd ki a generálási paramétereket, majd kattints a <b>Becslés indítása</b> gombra.</div>', unsafe_allow_html=True)
            st.info("A kijelzett értékek aggregált várható eredmények, nem egy konkrét gráf tényleges MOHO-kimenetei. Az automatikus mód akkor használja a random_stratified modelleket, ha a bemenet illeszkedik egy már vizsgált feltételcsoporthoz; új feltételeknél az unseen_condition modelleket választja.")

    # A tartományfigyelmeztetés az aktuális család tanító adatainak lefedettségét mutatja.
    family_data = dataset[dataset["Model"] == family]
    if not family_data.empty:
        out_of_range = []
        for label, value, col_name in [
            ("Vertices", vertices, "Vertices"), ("Edges", edges, "Edges"),
            ("M", m_value, "M parameter"), ("FullAmount", full_amount, "FullAmount"),
        ]:
            low, high = float(family_data[col_name].min()), float(family_data[col_name].max())
            if value < low or value > high:
                out_of_range.append(f"{label}: {low:,.2f}–{high:,.2f}".replace(",", " "))
        if out_of_range:
            st.markdown('<div class="warn"><b>Figyelem:</b> legalább egy megadott paraméter kívül esik a kiválasztott gráfcsalád adatbázisban szereplő tartományán. Az ilyen extrapoláció megbízhatósága nem igazolt; az eredményt kezeld kifejezetten bizonytalan becslésként. Lefedettség: ' + "; ".join(out_of_range) + ".</div>", unsafe_allow_html=True)

with data_tab:
    section_heading("Az adathalmaz feltárása", "Szűrj gráfcsalád szerint, és vizsgáld meg az adatok eloszlását.")
    selected_family = st.selectbox("Megjelenített gráfcsalád", ["Mindhárom", "ER", "BA", "MBA"], key="data_family")
    filtered = dataset.copy() if selected_family == "Mindhárom" else dataset[dataset["Model"] == selected_family].copy()
    a, b, c = st.columns(3)
    with a: metric_card("Szűrt rekord", f"{len(filtered):,}".replace(",", " "), "aktuális szűrés")
    with b: metric_card("Csúcsszám medián", f"{filtered['Vertices'].median():,.0f}".replace(",", " "), "Vertices")
    with c: metric_card("Medián redukció", f"{filtered['Reduction_Percent'].median():.2f}%", "Reduction_Percent")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Rekordok csúcsszám szerint")
        fig = px.histogram(filtered, x="Vertices", color="Model", nbins=24, barmode="overlay", opacity=.78, template=PLOT_TEMPLATE)
        fig.update_layout(height=330, margin=dict(l=10,r=10,t=20,b=10), font=dict(family=PLOT_FONT), legend_title_text="Gráfcsalád")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Irányított sűrűség és redukció")
        fig = px.scatter(filtered, x="Density_Directed", y="Reduction_Percent", color="Model", opacity=.55, hover_data=["Vertices", "Edges", "M parameter"], template=PLOT_TEMPLATE)
        fig.update_layout(height=330, margin=dict(l=10,r=10,t=20,b=10), font=dict(family=PLOT_FONT), xaxis_title="Irányított sűrűség (%)", yaxis_title="Redukció (%)")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Összefoglaló gráfcsaládonként")
    summary = filtered.groupby("Model").agg(
        Rekordok=("Sample_ID", "count"),
        Átlagos_csúcsszám=("Vertices", "mean"),
        Átlagos_élszám=("Edges", "mean"),
        Átlagos_körszám=("CyclesFound", "mean"),
        Átlagos_redukció=("Reduction_Percent", "mean"),
    ).reset_index()
    st.dataframe(summary, hide_index=True, use_container_width=True)
    with st.expander("A szűrt adatok első 100 sora"):
        st.dataframe(filtered[["Sample_ID", "Model", "Vertices", "Edges", "M parameter", "FullAmount", "CyclesFound", "RemovedEdges", "ReducedValue", "Reduction_Percent"]].head(100), hide_index=True, use_container_width=True)

with eval_tab:
    section_heading("Modellértékelés", "A tesztmetrikák külön megtekinthetők a véletlen és az ismeretlen feltételcsoportos felosztásra.")
    split_options = {"random_stratified": "Véletlen, rétegzett tesztfelosztás", "unseen_condition": "Korábban nem látott feltételcsoportok"}
    split = st.selectbox("Értékelési protokoll", list(split_options), format_func=lambda x: split_options[x])
    target = st.selectbox("Célváltozó", list(TARGET_LABELS), format_func=lambda x: TARGET_LABELS[x])
    metric_name = st.selectbox("Összehasonlítási mutató", ["MAE", "RMSE", "R2"], format_func=lambda x: {"MAE": "MAE – átlagos abszolút hiba", "RMSE": "RMSE – négyzetes hiba gyöke", "R2": "R² – magyarázott variancia"}[x])
    subset = metrics[(metrics["Split"] == split) & (metrics["Target"] == target)].copy()
    if subset.empty:
        st.warning("Ehhez a kombinációhoz nem található metrika.")
    else:
        subset["Modell"] = subset["Architecture"].map(ARCH_LABELS)
        best_index = subset[metric_name].idxmin() if metric_name != "R2" else subset[metric_name].idxmax()
        best_row = subset.loc[best_index]
        x1, x2, x3 = st.columns(3)
        with x1: metric_card("Legjobb modell", str(best_row["Modell"]), "a kiválasztott tesztmetrika alapján")
        with x2: metric_card(metric_name, f"{best_row[metric_name]:.5f}", TARGET_UNITS[target])
        with x3: metric_card("Tesztminták", f"{int(best_row['Test_N']):,}".replace(",", " "), "azonos split minden modellnél")
        fig = px.bar(subset, x="Modell", y=metric_name, color="Modell", text_auto=".4f", template=PLOT_TEMPLATE)
        fig.update_layout(height=330, showlegend=False, margin=dict(l=10,r=10,t=20,b=10), font=dict(family=PLOT_FONT), yaxis_title=metric_name)
        st.plotly_chart(fig, use_container_width=True)
        show_cols = ["Modell", "Train_N", "Validation_N", "Test_N", "Validation_MAE", "MAE", "RMSE", "R2", "Selected_By_Validation"]
        pretty = subset[show_cols].rename(columns={"Train_N":"Train", "Validation_N":"Validation", "Test_N":"Test", "Validation_MAE":"Validation MAE", "MAE":"Test MAE", "RMSE":"Test RMSE", "R2":"Test R²", "Selected_By_Validation":"Validation alapján kiválasztva"})
        st.dataframe(pretty, hide_index=True, use_container_width=True)

    st.markdown("#### Hibák eloszlása a teszthalmazon")
    pred_subset = predictions[(predictions["Split"] == split) & (predictions["Target"] == target)].copy()
    if not pred_subset.empty:
        pred_subset["Modell"] = pred_subset["Architecture"].map(ARCH_LABELS)
        fig = px.box(pred_subset, x="Modell", y="Absolute_Error", color="Modell", points=False, template=PLOT_TEMPLATE)
        fig.update_layout(height=300, showlegend=False, margin=dict(l=10,r=10,t=20,b=10), font=dict(family=PLOT_FONT), yaxis_title="Abszolút hiba")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Ehhez a kombinációhoz nincs betöltött tesztpredikciós részlet.")

with guide_tab:
    section_heading("Használati útmutató", "A grafikus felület a projekt gyökérmappájából indítható.")
    st.markdown("#### 1. Telepítés és első indítás")
    st.code("py -3.11 -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install --upgrade pip\npip install -r requirements.txt\nstreamlit run app.py", language="powershell")
    st.markdown("#### 2. A felület használata")
    st.markdown(
        """
        - **Áttekintés:** a projekt fő számai és a már elkészült modellválasztás.
        - **MOHO-becslés:** válaszd ki a gráfcsaládot, add meg a gráfparamétereket, jelöld ki az összehasonlítandó modelleket, majd indítsd el a becslést.
        - **Adathalmaz:** vizsgáld meg a gráfcsaládok, csúcsszámok, sűrűségek és redukciós értékek eloszlását.
        - **Modellértékelés:** hasonlítsd össze a modelleket külön-külön MAE, RMSE és R² alapján, mindkét spliten.
        """
    )
    st.markdown("#### 3. A becslés értelmezése")
    st.markdown('<div class="warn">A program aggregált gráfparaméterekből becsli a várható MOHO-kimeneteket. Mivel a jelenlegi adatbázis nem tartalmazza az egyes gráfok pontos csúcs- és él-listáját, a rendszer nem rekonstruál gráfot, nem detektál tényleges ciklusokat, és nem futtatja a MOHO algoritmust.</div>', unsafe_allow_html=True)
    st.markdown("#### 4. Fontos korlátok")
    st.markdown(
        """
        - A modellbecslés csak a rendelkezésre álló ER, BA és MBA szintetikus minták paramétertartományában értelmezhető megbízhatóbban.
        - A megadott paraméterek tartományon kívüli értékeinél a felület figyelmeztetést jelenít meg; az extrapoláció pontossága nincs igazolva.
        - A felület nem indít új tanítást. A `results/models` mappában tárolt artefaktumokat és a `results` mérési riportjait olvassa.
        - A becslési nézet alapértelmezésben automatikusan választ: az adatbázisban már reprezentált feltételcsoportokhoz `random_stratified`, új (Model, V, M) kombinációkhoz `unseen_condition` modellt használ.
        - A CompactMLP és DeepMLP a modellértékelésben mindkét felosztásban összehasonlításként megmarad. A becslési nézet az adott feladatra validációval kiválasztott architektúrát javasolja; a többi modell csak kísérleti összehasonlításként jeleníthető meg.
        - A CyclesFound, RemovedEdges és Reduction_Percent célokat a megfelelő modell becsüli; a ReducedValue az adatbázisban érvényes `ReducedValue = FullAmount × Reduction_Percent / 100` összefüggésből származik, hogy a két kimenet ne mondjon ellent egymásnak.
        """
    )

st.markdown(" ")
st.divider()
st.caption("MOHO Graph Lab · Mélytanulás projekt · A megjelenített becslések és metrikák a mellékelt projektadatokból származnak.")
