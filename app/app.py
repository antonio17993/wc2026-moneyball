"""
Mundial 2026 Moneyball — dashboard interactivo en Streamlit.

Consume los datos procesados (data/processed/) y los artefactos de modelo
(models/) generados por notebooks/moneyball_analysis.ipynb. No reentrena
nada: todo lo pesado ya se ejecuto y se guardo, la app solo carga y sirve.

Ejecutar con:
    streamlit run app/app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from theme import (
    AQUA, AXIS, BLUE, CATEGORICAL, CRITICAL, GOOD, GRIDLINE, INK_MUTED,
    INK_PRIMARY, ORANGE, SEQ_BLUE, SURFACE, YELLOW, style_fig,
)

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

st.set_page_config(page_title="Mundial 2026 Moneyball", page_icon="⚽", layout="wide")


# ---------------------------------------------------------------------------
# carga de datos (cacheada)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    matches = pd.read_csv(DATA_DIR / "matches.csv", parse_dates=["date"])
    team_match = pd.read_csv(DATA_DIR / "team_match.csv")
    player_tournament = pd.read_csv(DATA_DIR / "player_tournament.csv")
    clusters = pd.read_csv(MODELS_DIR / "player_clusters.csv")
    xg_summary = pd.read_csv(MODELS_DIR / "team_xg_summary.csv")
    furthest = pd.read_csv(MODELS_DIR / "team_furthest_stage.csv")
    with open(MODELS_DIR / "outcome_model_metrics.json") as f:
        metrics = json.load(f)
    with open(MODELS_DIR / "outcome_model_features.json") as f:
        features = json.load(f)
    with open(MODELS_DIR / "cluster_profile.json") as f:
        cluster_profile = json.load(f)
    model = joblib.load(MODELS_DIR / "outcome_model.joblib")
    return dict(
        matches=matches, team_match=team_match, player_tournament=player_tournament,
        clusters=clusters, xg_summary=xg_summary, furthest=furthest,
        metrics=metrics, features=features, cluster_profile=cluster_profile, model=model,
    )


data = load_data()
matches, team_match = data["matches"], data["team_match"]

STAGE_ORDER = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L",
               "Round of 32", "Round of 16", "Quarter-final", "Semi-final",
               "Bronze final", "Final"]

st.title("⚽ Mundial 2026 — Moneyball")
st.caption(
    "Datos oficiales FIFA PMSR de los 104 partidos del torneo. "
    "Proyecto de portfolio: limpieza de datos, ML supervisado y no supervisado, "
    "servidos en un dashboard interactivo — sin reentrenar nada en caliente."
)

tabs = st.tabs([
    "Resumen del torneo", "Comparador de equipos", "Modelo de resultado",
    "Arquetipos de jugador", "xG vs. goles",
])

# ===========================================================================
# TAB 1 — resumen
# ===========================================================================
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Partidos", f"{len(matches)}")
    c2.metric("Selecciones", f"{team_match['team'].nunique()}")
    total_goals = team_match["goals_for"].sum()
    c3.metric("Goles totales", f"{total_goals:.0f}")
    c4.metric("Goles / partido", f"{total_goals/len(matches):.2f}")

    final = matches[matches.stage == "Final"].iloc[0]
    st.info(
        f"**Final:** {final.home_team} {final.home_goals_title:.0f} - "
        f"{final.away_goals_title:.0f} {final.away_team} · {final.stadium} · "
        f"{final.date.strftime('%d %B %Y')}"
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Fase mas lejos alcanzada")
        furthest = data["furthest"].sort_values("rank", ascending=False).head(12)
        fig = px.bar(
            furthest, x="rank", y="team", orientation="h",
            text="furthest_stage", color_discrete_sequence=[BLUE],
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(visible=False)
        style_fig(fig, height=430, showlegend=False, title="Top 12 selecciones")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Selecciones mas goleadoras")
        goals_by_team = (
            team_match.groupby("team")["goals_for"].sum().sort_values(ascending=False).head(12)
        ).reset_index()
        fig = px.bar(
            goals_by_team, x="goals_for", y="team", orientation="h",
            text="goals_for", color_discrete_sequence=[ORANGE],
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(visible=False)
        style_fig(fig, height=430, showlegend=False, title="Goles totales en el torneo")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Todos los partidos")
    show_cols = ["match_no", "date", "stage", "group", "home_team", "home_goals_title",
                 "away_goals_title", "away_team", "stadium"]
    st.dataframe(
        matches[show_cols].rename(columns={
            "match_no": "#", "date": "Fecha", "stage": "Fase", "group": "Grupo",
            "home_team": "Local", "home_goals_title": "G.L", "away_goals_title": "G.V",
            "away_team": "Visitante", "stadium": "Estadio",
        }),
        use_container_width=True, hide_index=True, height=300,
    )

# ===========================================================================
# TAB 2 — comparador de equipos
# ===========================================================================
with tabs[1]:
    st.subheader("Comparador de equipos")
    teams_sorted = sorted(team_match["team"].unique())
    c1, c2 = st.columns(2)
    team_a = c1.selectbox("Equipo A", teams_sorted, index=teams_sorted.index("Spain") if "Spain" in teams_sorted else 0)
    team_b = c2.selectbox("Equipo B", teams_sorted, index=teams_sorted.index("Argentina") if "Argentina" in teams_sorted else 1)

    radar_metrics = {
        "stat__possession_pct": "Posesion",
        "stat__pass_completion_pct": "Precision de pase",
        "stat__xg": "xG",
        "stat__completed_line_breaks": "Line breaks completados",
        "stat__defensive_pressures_direct": "Presiones defensivas",
        "stat__total_distance_km": "Distancia recorrida",
    }
    cols = list(radar_metrics.keys())
    team_avg = team_match.groupby("team")[cols].mean()
    # normalizamos a percentil 0-100 entre todas las selecciones para que el
    # radar sea comparable entre metricas con escalas muy distintas
    pct = team_avg.rank(pct=True) * 100

    fig = go.Figure()
    for team, color in [(team_a, BLUE), (team_b, ORANGE)]:
        if team in pct.index:
            vals = pct.loc[team, cols].tolist()
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=list(radar_metrics.values()) + [list(radar_metrics.values())[0]],
                fill="toself", name=team, line=dict(color=color, width=2), opacity=0.75,
            ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRIDLINE)))
    style_fig(fig, height=480, title="Perfil de juego (percentil respecto a las 48 selecciones)")
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Cada eje esta normalizado a percentil (0-100) entre las 48 selecciones del "
        "torneo, con la media de todos sus partidos jugados — asi se puede comparar "
        "posesion (%) con distancia (km) en el mismo grafico sin que una escala "
        "domine a la otra."
    )

    st.subheader("Estadisticas medias por partido")
    compare_df = team_avg.loc[[t for t in [team_a, team_b] if t in team_avg.index], cols]
    compare_df.columns = list(radar_metrics.values())
    st.dataframe(compare_df.round(2).T, use_container_width=True)

    h2h = matches[
        ((matches.home_team == team_a) & (matches.away_team == team_b))
        | ((matches.home_team == team_b) & (matches.away_team == team_a))
    ]
    if len(h2h):
        st.subheader("Enfrentamientos directos en el torneo")
        st.dataframe(
            h2h[["match_no", "stage", "home_team", "home_goals_title", "away_goals_title", "away_team"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.caption(f"{team_a} y {team_b} no se enfrentaron en este torneo.")

# ===========================================================================
# TAB 3 — modelo de resultado
# ===========================================================================
with tabs[2]:
    metrics = data["metrics"]
    st.subheader("¿Que predice ganar un partido?")
    st.markdown(
        "Dos modelos de clasificacion (W/D/L) validados con `StratifiedGroupKFold` "
        "agrupando por partido, para que las dos filas de un mismo partido nunca "
        "queden repartidas entre train y test."
    )

    comp = pd.DataFrame(metrics["comparison"])
    fig = px.bar(
        comp, x="modelo", y="accuracy", color="features", barmode="group",
        color_discrete_sequence=[BLUE, ORANGE], text_auto=".0%",
    )
    fig.add_hline(y=metrics["baseline_accuracy"], line_dash="dash", line_color=INK_MUTED,
                   annotation_text=f"baseline {metrics['baseline_accuracy']:.0%}")
    fig.update_yaxes(tickformat=".0%", range=[0, 0.8], title="Accuracy (CV)")
    style_fig(fig, height=420, title="Precision por modelo", legend_title=None)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Mejor modelo:** {metrics['best_model']}")
        st.markdown(f"Accuracy: **{metrics['best_accuracy']:.1%}** · Macro F1: **{metrics['best_macro_f1']:.2f}**")
        cm = np.array(metrics["confusion_matrix"])
        labels = metrics["confusion_labels"]
        fig = px.imshow(
            cm, x=labels, y=labels, text_auto=True,
            color_continuous_scale=SEQ_BLUE, labels=dict(x="Prediccion", y="Real", color="Partidos"),
        )
        style_fig(fig, height=380, title="Matriz de confusion")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        top_feats = pd.DataFrame(metrics["top_features"]).set_index("feature")["W"].sort_values()
        top_feats.index = top_feats.index.str.replace("stat__", "").str.replace("phase__", "")
        colors = [GOOD if v > 0 else CRITICAL for v in top_feats.values]
        fig = px.bar(x=top_feats.values, y=top_feats.index, orientation="h")
        fig.update_traces(marker_color=colors)
        style_fig(fig, height=460, title="Variables mas asociadas a ganar", showlegend=False)
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None)
        st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "Con solo 208 filas equipo-partido, el modelo generaliza de forma modesta "
        "(no es un predictor de apuestas). Casi nunca acierta un empate (recall ~4%): "
        "limitacion documentada, no oculta.",
        icon="⚠️",
    )

    st.subheader("Simulador: probabilidad de resultado")
    st.caption(
        "Ajusta el perfil de juego de un equipo hipotetico y el modelo (ya entrenado, "
        "no se reentrena aqui) estima la probabilidad de W/D/L. El resto de variables "
        "se fija en la mediana del torneo."
    )

    feat_cols = data["features"]["feature_cols"]
    medians = team_match[feat_cols].median()

    sim_cols = st.columns(4)
    possession = sim_cols[0].slider("Posesion (%)", 20, 80, 50)
    xg = sim_cols[1].slider("xG", 0.0, 4.0, float(round(medians["stat__xg"], 1)), step=0.1)
    pass_pct = sim_cols[2].slider("Precision de pase (%)", 50, 95, int(medians["stat__pass_completion_pct"]))
    pressures = sim_cols[3].slider("Presiones defensivas directas", 0, 60, int(medians["stat__defensive_pressures_direct"]))

    sim_row = medians.copy()
    sim_row["stat__possession_pct"] = possession
    sim_row["stat__xg"] = xg
    sim_row["stat__pass_completion_pct"] = pass_pct
    sim_row["stat__defensive_pressures_direct"] = pressures

    X_sim = pd.DataFrame([sim_row])[feat_cols]
    proba = data["model"].predict_proba(X_sim)[0]
    classes = data["model"].classes_
    proba_df = pd.DataFrame({"resultado": classes, "probabilidad": proba}).set_index("resultado").loc[["W", "D", "L"]]

    fig = px.bar(
        proba_df.reset_index(), x="resultado", y="probabilidad", text_auto=".0%",
        color="resultado", color_discrete_map={"W": GOOD, "D": INK_MUTED, "L": CRITICAL},
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title=None)
    style_fig(fig, height=360, title="Probabilidad estimada", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# TAB 4 — arquetipos de jugador
# ===========================================================================
with tabs[3]:
    clusters = data["clusters"]
    st.subheader("Arquetipos de jugador (PCA + KMeans, sin usar la posicion oficial)")

    archetype_colors = {name: CATEGORICAL[i] for i, name in enumerate(sorted(clusters["archetype"].unique()))}

    c1, c2 = st.columns([1, 3])
    team_filter = c1.multiselect("Filtrar por seleccion", sorted(clusters["team"].unique()))
    archetype_filter = c1.multiselect("Filtrar por arquetipo", sorted(clusters["archetype"].unique()))

    filtered = clusters.copy()
    if team_filter:
        filtered = filtered[filtered.team.isin(team_filter)]
    if archetype_filter:
        filtered = filtered[filtered.archetype.isin(archetype_filter)]

    with c2:
        fig = px.scatter(
            filtered, x="pca1", y="pca2", color="archetype",
            hover_data=["player", "team", "matches_played", "line_break_completion_pct"],
            color_discrete_map=archetype_colors, opacity=0.75,
        )
        fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color=SURFACE)))
        style_fig(fig, height=520, title="Espacio de arquetipos (componentes PCA)", legend_title=None)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Jugadores de mayor volumen + eficacia por arquetipo")
    st.caption(
        "Volumen alto de intentos de line break (top 40% de su arquetipo) y, dentro de "
        "esos, mayor % de acierto — la version literal de 'moneyball' del proyecto."
    )
    vol_threshold = clusters.groupby("archetype")["line_breaks_attempted_per_match"].transform(
        lambda s: s.quantile(0.6)
    )
    standouts = clusters[clusters.line_breaks_attempted_per_match >= vol_threshold]
    standouts = standouts.sort_values("line_break_completion_pct", ascending=False)
    standouts = standouts.groupby("archetype").head(5)
    st.dataframe(
        standouts[["archetype", "player", "team", "matches_played",
                   "line_breaks_completed_per_match", "line_break_completion_pct"]].rename(columns={
            "archetype": "Arquetipo", "player": "Jugador", "team": "Seleccion",
            "matches_played": "Partidos", "line_breaks_completed_per_match": "Line breaks / partido",
            "line_break_completion_pct": "% acierto",
        }),
        use_container_width=True, hide_index=True,
    )

# ===========================================================================
# TAB 5 — xG vs goles
# ===========================================================================
with tabs[4]:
    xg_summary = data["xg_summary"]
    st.subheader("Goles reales vs. xG acumulado")
    st.caption(
        "Equipos con al menos 3 partidos con dato de xG disponible. Valores positivos "
        "= marcaron mas de lo que sus ocasiones sugerian (clinicos); negativos = menos."
    )

    ranked = xg_summary.sort_values("diff")
    colors = [CRITICAL if v < 0 else GOOD for v in ranked["diff"]]
    fig = px.bar(ranked, x="diff", y="team", orientation="h")
    fig.update_traces(marker_color=colors)
    fig.update_yaxes(title=None)
    fig.update_xaxes(title="Goles reales − xG")
    style_fig(fig, height=900, title="Sobre/bajo rendimiento goleador", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("¿La eficacia goleadora predice lo lejos que se llega?")
    fig = px.scatter(
        xg_summary, x="diff_per_match", y="rank", text="team",
        color_discrete_sequence=[BLUE],
    )
    fig.update_traces(textposition="top center", marker=dict(size=9))
    fig.update_yaxes(
        title="Fase alcanzada (mayor = mas lejos)",
        tickvals=list(range(len(STAGE_ORDER))), ticktext=STAGE_ORDER,
    )
    fig.update_xaxes(title="Goles − xG por partido")
    corr = xg_summary["diff_per_match"].corr(xg_summary["rank"])
    style_fig(fig, height=550, title=f"Correlacion: {corr:.2f} (debil)")
    st.plotly_chart(fig, use_container_width=True)

    spain = xg_summary[xg_summary.team == "Spain"]
    if len(spain):
        row = spain.iloc[0]
        st.info(
            f"**España (campeona):** {row.goals:.0f} goles vs. {row.xg:.2f} xG "
            f"({row['diff']:+.1f}) — ganó el Mundial sin ser el equipo más clínico "
            f"del torneo.",
            icon="🏆",
        )

st.divider()
st.caption(
    "Datos: informes oficiales FIFA PMSR (Physical & Match Summary Report), "
    "104 partidos del Mundial 2026. Proyecto de portfolio — ver README para "
    "metodologia completa y limitaciones."
)
