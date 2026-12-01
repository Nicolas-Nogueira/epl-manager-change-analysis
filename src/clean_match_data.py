"""Extract and validate Premier League club-season statistics."""

import pandas as pd

from config import PROCESSED, RAW, season_label, standardize_club


RAW_FILE = RAW / "epl_club_season_totals.csv"
OUT_FILE = PROCESSED / "epl_club_season_totals_clean.csv"

STAT_NAMES = {
    "Pos": "position",
    "Points": "points",
    "Win": "wins",
    "Draw": "draws",
    "Loss": "losses",
    "GF": "goals_for",
    "GA": "goals_against",
    "GD": "goal_difference",
}


def extract_stats(raw: pd.DataFrame, side: str) -> pd.DataFrame:
    """Read the season totals recorded for clubs on one side of a fixture."""
    column_map = {"Season": "season", f"{side}Team": "team"}
    for suffix, name in STAT_NAMES.items():
        column_map[f"Season{suffix}{side}"] = name

    return raw[list(column_map)].rename(columns=column_map)


def main():
    raw = pd.read_csv(RAW_FILE, dtype={"Season": "string"})

    records = pd.concat(
        [extract_stats(raw, "Home"), extract_stats(raw, "Away")],
        ignore_index=True,
    )

    records["team"] = records["team"].map(standardize_club, na_action="ignore")

    # The CSV uses codes like "0001" and "2526".
    # Convert them to "2000-01" and "2025-26" for joining with other files.
    start_year = 2000 + records["season"].str[:2].astype(int)
    records["season"] = start_year.map(season_label)

    for column in STAT_NAMES.values():
        records[column] = pd.to_numeric(records[column], errors="coerce")

    # Collapse identical copies, then flag clubs with competing totals.
        keys = ["season", "team"]

    # Give each club one record per match, then total its results.
    home = raw[["Season", "HomeTeam", "HomeGoal", "AwayGoal"]].copy()
    away = raw[["Season", "AwayTeam", "AwayGoal", "HomeGoal"]].copy()
    home.columns = away.columns = ["season", "team", "goals_for", "goals_against"]

    games = pd.concat([home, away], ignore_index=True)
    games["team"] = games["team"].map(standardize_club)
    games["season"] = (2000 + games["season"].str[:2].astype(int)).map(season_label)

    games["wins"] = games["goals_for"] > games["goals_against"]
    games["draws"] = games["goals_for"] == games["goals_against"]
    games["losses"] = games["goals_for"] < games["goals_against"]

    stats_to_check = ["wins", "draws", "losses", "goals_for", "goals_against"]
    actual = games.groupby(keys, as_index=False)[stats_to_check].sum()
    actual["goal_difference"] = actual["goals_for"] - actual["goals_against"]
    stats_to_check.append("goal_difference")

    # Keep only reported standings that agree with the match results.
    clean = records.drop_duplicates().merge(actual, on=keys + stats_to_check)

    # Resolve the two remaining disagreements using the final standings.
    bolton = clean["season"].eq("2005-06") & clean["team"].eq("Bolton Wanderers")
    everton = clean["season"].eq("2023-24") & clean["team"].eq("Everton")
    clean = clean.loc[
        (~bolton | clean["position"].eq(8))
        & (~everton | clean["points"].eq(40))
    ]

    if (
        len(clean) != 520
        or not clean.groupby("season").size().eq(20).all()
        or clean.duplicated(keys).any()
        or clean.duplicated(["season", "position"]).any()
        or not clean["position"].between(1, 20).all()
    ):
        raise ValueError("Expected 520 club-seasons with unique clubs and positions.")

    columns = keys + list(STAT_NAMES.values())
    clean = clean[columns].sort_values(["season", "position"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT_FILE, index=False)
    print(f"Clean club-seasons: {len(clean):,}")


if __name__ == "__main__":
    main()