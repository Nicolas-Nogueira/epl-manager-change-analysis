"""
Collect and clean Premier League match data (Dataset 1) using soccerdata's FBref reader.

Outputs
-------
data/raw/EPL_Match_Data_2000_2026.csv   raw schedule pulled from FBref via soccerdata
data/processed/epl_matches_clean.csv    cleaned, one row per match

Run from the project root:
    python src/clean_match_data.py            # download via soccerdata (cached)
    python src/clean_match_data.py --offline  # rebuild from the saved raw csv
"""
import argparse
import re

import pandas as pd

from config import (FIRST_SEASON, LAST_SEASON, PROCESSED, RAW,
                    season_label, standardize_club)

RAW_FILE = RAW / "EPL_Match_Data_2000_2026.csv"
OUT_FILE = PROCESSED / "epl_matches_clean.csv"



#Collect
def collect() -> pd.DataFrame:
    import soccerdata as sd

    # '2020-2021' strings are unambiguous; a bare 2021 is read as 2020-21 by soccerdata.
    seasons = [f"{y}-{y + 1}" for y in range(FIRST_SEASON, LAST_SEASON + 1)]
    fbref = sd.FBref(leagues="ENG-Premier League", seasons=seasons)
    raw = fbref.read_schedule().reset_index()
    raw.to_csv(RAW_FILE, index=False)
    print(f"Saved raw data: {RAW_FILE} ({len(raw):,} rows)")
    print("Columns:", list(raw.columns))
    return raw



#Clean
def parse_score(score):
    """'2–1' (en dash) or '2-1' -> (2, 1). Blank/unplayed -> (NA, NA).
    Penalty scores like '1 (4)–(2) 1' are not used in the league, so ignored."""
    if pd.isna(score):
        return (pd.NA, pd.NA)
    m = re.match(r"^\s*(\d+)\s*[–\-—]\s*(\d+)\s*$", str(score))
    return (int(m.group(1)), int(m.group(2))) if m else (pd.NA, pd.NA)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    needed = ["date", "home_team", "away_team", "score"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Expected columns not found: {missing}. Available: {list(df.columns)}")

    # Split the score string into goals
    goals = df["score"].apply(parse_score)
    df["home_goals"] = [g[0] for g in goals]
    df["away_goals"] = [g[1] for g in goals]

    # Types + drop unplayed/postponed fixtures
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_goals", "away_goals"])
    df[["home_goals", "away_goals"]] = df[["home_goals", "away_goals"]].astype(int)

    # Standardize club names so they merge with the other datasets
    df["home_team"] = df["home_team"].apply(standardize_club)
    df["away_team"] = df["away_team"].apply(standardize_club)

    # Season from the DATE (Aug-May): Jul-Dec -> that year, Jan-Jun -> previous year
    df["season_start"] = df["date"].apply(lambda d: d.year if d.month >= 7 else d.year - 1)
    df["season"] = df["season_start"].apply(season_label)

    # Full-time result derived from goals: H / D / A
    df["result"] = "D"
    df.loc[df.home_goals > df.away_goals, "result"] = "H"
    df.loc[df.home_goals < df.away_goals, "result"] = "A"

    df = df.drop_duplicates(subset=["date", "home_team", "away_team"])
    df = df.sort_values(["date", "home_team"]).reset_index(drop=True)
    return df[["season", "season_start", "date", "home_team", "away_team",
               "home_goals", "away_goals", "result"]]



#Validate
def validate(df: pd.DataFrame) -> None:
    problems = []
    for season, g in df.groupby("season"):
        teams = set(g.home_team) | set(g.away_team)
        if len(g) != 380:
            problems.append(f"{season}: {len(g)} matches (expected 380)")
        if len(teams) != 20:
            problems.append(f"{season}: {len(teams)} teams (expected 20)")
    expected = LAST_SEASON - FIRST_SEASON + 1
    if df.season.nunique() != expected:
        problems.append(f"{df.season.nunique()} seasons found (expected {expected})")
    if problems:
        print("\nVALIDATION WARNINGS")
        print("\n".join(" - " + p for p in problems))
    else:
        print("Validation passed: 380 matches and 20 teams in every season.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true",
                    help="skip downloading and rebuild from the saved raw csv")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_FILE) if args.offline else collect()
    df = clean(raw)
    validate(df)
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE} ({len(df):,} matches)")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()