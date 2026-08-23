"""
Limpieza y normalizacion del Excel maestro (extraido de los 104 informes
oficiales FIFA PMSR del Mundial 2026) en tablas tidy listas para analisis.

El Excel fuente se construyo incrementalmente partido a partido (M01-M104,
ver la hoja Extraction_Log y las hojas Update_M*_QA), y el proceso de
extraccion de texto de los PDF cambio de convencion de nombres varias veces
por el camino. Este script documenta y corrige esas inconsistencias en un
unico sitio en vez de dejar que se propaguen al analisis.

Uso:
    python src/data_prep.py

Entrada:
    data/raw/wc2026_pmsr_master.xlsx

Salida (data/processed/):
    matches.csv            - 1 fila por partido
    team_match.csv         - 1 fila por (partido, equipo): metricas + fases de juego
    player_match.csv       - 1 fila por (partido, equipo, jugador): line breaks + fisico
    player_tournament.csv  - 1 fila por jugador: agregados de todo el torneo
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).parent.parent / "data" / "raw" / "wc2026_pmsr_master.xlsx"
OUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. alias de metricas: el pipeline de extraccion origen renombro las mismas
#    metricas varias veces segun el lote de partidos (ver README del repo).
#    Se comprobo que, para cada grupo, la suma de partidos cubiertos por
#    todos los alias es exactamente 104/104 (cobertura total, sin solape).
# ---------------------------------------------------------------------------
METRIC_ALIASES = {
    "xg": "xg",
    "xg_expected_goals": "xg",
    "total_distance_covered": "total_distance_km",
    "total_distance_covered_km": "total_distance_km",
    "total_distance_km": "total_distance_km",
    "zone4_low_speed_sprinting": "zone4_lss_km",
    "zone4_low_speed_sprinting_km": "zone4_lss_km",
    "zone4_lss_km": "zone4_lss_km",
    "zone4_lss_20_25": "zone4_lss_km",
    "zone_4__low_speed_sprinting_20_25_km/h": "zone4_lss_km",
    "defensive_pressures_direct": "defensive_pressures_direct",
    "def_pressures_direct": "defensive_pressures_direct",
    "defensive_pressures_applied_direct": "defensive_pressures_direct",
    "defensive_pressures_applied_direct_pressures": "defensive_pressures_direct",
    "receptions_final_third": "receptions_final_third",
    "receptions_in_final_third": "receptions_final_third",
    "receptions_in_the_final_third": "receptions_final_third",
    "passes_complete": "total_passes_complete",
    "total_passes_complete": "total_passes_complete",
    "attempts_on_target": "attempts_on_target",
    "attempts_at_goal_on_target": "attempts_on_target",
    "attempts_goal": "attempts_goal",  # cobertura muy baja (4/104), se conserva pero no se usa como feature de modelo
    # metricas sin alias (nombre estable en las 104 filas)
    "possession_pct": "possession_pct",
    "goals": "goals",
    "pass_completion_pct": "pass_completion_pct",
    "completed_line_breaks": "completed_line_breaks",
    "defensive_line_breaks": "defensive_line_breaks",
    "crosses": "crosses",
    "ball_progressions": "ball_progressions",
    "forced_turnovers": "forced_turnovers",
    "second_balls": "second_balls",
}

STAGE_ALIASES = {
    "R32": "Round of 32",
}

VALUE_RE = re.compile(r"(-?[\d.]+)\s*(?:%|km/h|km)?\s*(?:\(([\-\d.]+)\))?")


def parse_value(raw):
    """'57.1%' -> 57.1 | '16 (4)' -> (16, 4) | '90 %' -> 90.0"""
    if raw is None:
        return None, None
    raw = str(raw).strip()
    m = VALUE_RE.match(raw)
    if not m:
        return None, None
    primary = float(m.group(1))
    secondary = float(m.group(2)) if m.group(2) is not None else None
    return primary, secondary


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


# ---------------------------------------------------------------------------
# carga de hojas
# ---------------------------------------------------------------------------
def load_sheets():
    xls = pd.ExcelFile(RAW_PATH)
    file_index = pd.read_excel(xls, "File_Index")
    team_key_stats = pd.read_excel(xls, "Team_Key_Stats")
    phases_play = pd.read_excel(xls, "Phases_Play")
    linebreaks_player = pd.read_excel(xls, "LineBreaks_Player")
    physical_player = pd.read_excel(xls, "Physical_Player")
    return file_index, team_key_stats, phases_play, linebreaks_player, physical_player


# ---------------------------------------------------------------------------
# matches.csv
# ---------------------------------------------------------------------------
SCORE_RE = re.compile(r"^(.*?)\s+(\d+)\s*-\s*(\d+)\s+(.*)$")


def build_matches(file_index: pd.DataFrame) -> pd.DataFrame:
    df = file_index.copy()
    df["stage"] = df["group"].replace(STAGE_ALIASES)
    df["is_knockout"] = ~df["stage"].isin(list("ABCDEFGHIJKL"))
    df["date"] = pd.to_datetime(df["date"], format="%d %B %Y", errors="coerce")

    parsed = df["title"].str.extract(SCORE_RE)
    df["home_goals_title"] = parsed[1].astype("float")
    df["away_goals_title"] = parsed[2].astype("float")

    df = df.rename(columns={"team1": "home_team", "team2": "away_team"})
    cols = [
        "match_no", "stage", "group", "date", "kickoff", "stadium",
        "home_team", "away_team", "home_goals_title", "away_goals_title",
        "is_knockout", "file_name",
    ]
    return df[cols].sort_values("match_no").reset_index(drop=True)


# ---------------------------------------------------------------------------
# team_match.csv
# ---------------------------------------------------------------------------
def build_team_match(team_key_stats: pd.DataFrame, phases_play: pd.DataFrame,
                      matches: pd.DataFrame) -> pd.DataFrame:
    tks = team_key_stats.copy()
    tks = tks[tks["team"] != "contested"].copy()
    tks["metric_canonical"] = tks["metric"].map(METRIC_ALIASES).fillna(tks["metric"])

    parsed = tks["value"].map(parse_value)
    tks["value_primary"] = [p[0] for p in parsed]
    tks["value_secondary"] = [p[1] for p in parsed]

    # si una metrica-partido-equipo aparece con mas de un alias (no deberia,
    # dada la cobertura sin solape verificada), nos quedamos con la primera
    # aparicion para no romper el pivot.
    tks = tks.drop_duplicates(subset=["match_no", "team", "metric_canonical"], keep="first")

    wide = tks.pivot(index=["match_no", "team"], columns="metric_canonical", values="value_primary")
    wide.columns = [f"stat__{c}" for c in wide.columns]
    wide = wide.reset_index()

    # fases de juego: "section__phase" como columna, valor = porcentaje
    ph = phases_play.copy()
    ph["section_norm"] = ph["section"].str.replace("Out Of Possession", "Out of Possession")
    ph["col"] = "phase__" + ph["section_norm"].map(slug) + "__" + ph["phase"].map(slug)
    phase_wide = ph.pivot_table(
        index=["match_no", "team"], columns="col", values="percentage", aggfunc="first"
    ).reset_index()

    team_match = wide.merge(phase_wide, on=["match_no", "team"], how="outer")

    # contexto de partido: rival, condicion (local/visitante), fase, resultado
    home = matches[["match_no", "home_team", "away_team", "stage", "group", "date", "is_knockout"]]
    team_match = team_match.merge(home, on="match_no", how="left")

    def opponent(row):
        return row["away_team"] if row["team"] == row["home_team"] else row["home_team"]

    team_match["opponent"] = team_match.apply(opponent, axis=1)
    team_match["is_home"] = team_match["team"] == team_match["home_team"]
    team_match = team_match.drop(columns=["home_team", "away_team"])

    # resultado: goles propios (de stat__goals) vs goles del rival en el mismo partido
    goals_by_match_team = team_match.set_index(["match_no", "team"])["stat__goals"]
    team_match["goals_for"] = team_match["stat__goals"]
    team_match["goals_against"] = team_match.apply(
        lambda r: goals_by_match_team.get((r["match_no"], r["opponent"]), np.nan), axis=1
    )
    team_match["goal_diff"] = team_match["goals_for"] - team_match["goals_against"]
    team_match["result"] = np.select(
        [team_match["goal_diff"] > 0, team_match["goal_diff"] == 0, team_match["goal_diff"] < 0],
        ["W", "D", "L"],
        default=None,
    )
    team_match["points"] = team_match["result"].map({"W": 3, "D": 1, "L": 0})

    return team_match.sort_values(["match_no", "team"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# player_match.csv + player_tournament.csv
# ---------------------------------------------------------------------------
def build_player_tables(linebreaks_player: pd.DataFrame, physical_player: pd.DataFrame,
                         matches: pd.DataFrame):
    lb = linebreaks_player.drop(columns=["file_name"], errors="ignore").copy()
    ph = physical_player.drop(columns=["file_name", "values_blob"], errors="ignore").copy()
    ph = ph.rename(columns={"page": "physical_page"})

    join_cols = ["match_no", "group", "date", "team", "shirt", "player"]
    player_match = lb.merge(
        ph.drop(columns=["group", "date"]), on=["match_no", "team", "shirt", "player"], how="left"
    )

    stage_map = matches.set_index("match_no")["stage"]
    player_match["stage"] = player_match["match_no"].map(stage_map)

    player_match = player_match.sort_values(["match_no", "team", "shirt"]).reset_index(drop=True)

    # agregados a nivel torneo (por jugador+equipo, algunos shirt pueden variar
    # de partido a partido asi que agrupamos por nombre+equipo)
    agg_cols_sum = [
        "line_breaks_attempted", "line_breaks_completed",
        "through", "around", "over", "pass", "cross",
        "total_distance_m", "zone1_m", "zone2_m", "zone3_m", "zone4_m", "zone5_m",
        "high_speed_runs_z3", "sprints_z4_z5",
    ]
    agg_cols_sum = [c for c in agg_cols_sum if c in player_match.columns]

    grp = player_match.groupby(["team", "player"], dropna=False)
    tournament = grp.agg(
        matches_played=("match_no", "nunique"),
        **{c: (c, "sum") for c in agg_cols_sum},
        top_speed_kmh_max=("top_speed_kmh", "max"),
        top_speed_kmh_avg=("top_speed_kmh", "mean"),
    ).reset_index()

    tournament["line_break_completion_pct"] = (
        100 * tournament["line_breaks_completed"] / tournament["line_breaks_attempted"].replace(0, np.nan)
    )
    for c in agg_cols_sum + ["total_distance_m"]:
        if c in tournament.columns:
            tournament[f"{c}_per_match"] = tournament[c] / tournament["matches_played"]

    return player_match, tournament


# ---------------------------------------------------------------------------
def main():
    print("Cargando hojas del Excel...")
    file_index, team_key_stats, phases_play, linebreaks_player, physical_player = load_sheets()

    print("Construyendo matches.csv...")
    matches = build_matches(file_index)

    print("Construyendo team_match.csv...")
    team_match = build_team_match(team_key_stats, phases_play, matches)

    print("Construyendo player_match.csv y player_tournament.csv...")
    player_match, player_tournament = build_player_tables(linebreaks_player, physical_player, matches)

    matches.to_csv(OUT_DIR / "matches.csv", index=False)
    team_match.to_csv(OUT_DIR / "team_match.csv", index=False)
    player_match.to_csv(OUT_DIR / "player_match.csv", index=False)
    player_tournament.to_csv(OUT_DIR / "player_tournament.csv", index=False)

    print(f"  matches.csv            -> {len(matches):,} filas")
    print(f"  team_match.csv         -> {len(team_match):,} filas, {team_match.shape[1]} columnas")
    print(f"  player_match.csv       -> {len(player_match):,} filas")
    print(f"  player_tournament.csv  -> {len(player_tournament):,} filas")
    print(f"Guardado en {OUT_DIR}/")


if __name__ == "__main__":
    main()
