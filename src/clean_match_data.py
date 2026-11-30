"""Extract and validate Premier League club-season statistics."""

import pandas as pd

from config import PROCESSED, RAW, season_label, standardize_club


RAW_FILE = RAW / "epl_club_season_totals.csv"
OUT_FILE = PROCESSED / "epl_matches_clean.csv"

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
    records = records.drop_duplicates().sort_values(keys)
    conflict = records.duplicated(keys, keep=False)

    matches_played = records["wins"] + records["draws"] + records["losses"]
    calculated_gd = records["goals_for"] - records["goals_against"]

    invalid = (
        records.isna().any(axis=1)
        | ~records["position"].between(1, 20)
        | matches_played.ne(38)
        | records["goal_difference"].ne(calculated_gd)
    )

    needs_review = conflict | invalid
    clean = records.loc[~needs_review]
    review = records.loc[needs_review].copy()
    review["conflicting_totals"] = conflict.loc[needs_review]
    review["failed_validation"] = invalid.loc[needs_review]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT_FILE, index=False)

    print(f"Club-seasons checked: {len(records[keys].drop_duplicates()):,}")
    print(f"Clean Club-seasons: {len(clean):,}")


if __name__ == "__main__":
    main()