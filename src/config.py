#Shared paths and constants for the project.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Season start years to collect (2000 -> 2000-01 ... 2025 -> 2025-26)
FIRST_SEASON = 2000
LAST_SEASON = 2025

RELEGATION_POSITIONS = (18, 19, 20)

# Canonical club names. Add aliases here as you find mismatches across sources.
CLUB_ALIASES = {
    "Manchester Utd": "Manchester United",
    "Man United": "Manchester United",
    "Man Utd": "Manchester United",
    "Man City": "Manchester City",
    "Newcastle Utd": "Newcastle United",
    "Newcastle": "Newcastle United",
    "Tottenham": "Tottenham Hotspur",
    "Spurs": "Tottenham Hotspur",
    "West Ham": "West Ham United",
    "West Brom": "West Bromwich Albion",
    "Wolves": "Wolverhampton Wanderers",
    "Brighton": "Brighton & Hove Albion",
    "Leeds": "Leeds United",
    "Leicester": "Leicester City",
    "Norwich": "Norwich City",
    "Sheffield Utd": "Sheffield United",
    "Sheffield": "Sheffield United",
    "Nott'ham Forest": "Nottingham Forest",
    "Nottm Forest": "Nottingham Forest",
    "Nottingham": "Nottingham Forest",
    "Luton": "Luton Town",
    "Cardiff": "Cardiff City",
    "Swansea": "Swansea City",
    "Hull": "Hull City",
    "Stoke": "Stoke City",
    "Huddersfield": "Huddersfield Town",
    "Bradford": "Bradford City",
    "Derby": "Derby County",
    "Ipswich": "Ipswich Town",
    "Blackburn": "Blackburn Rovers",
    "Bolton": "Bolton Wanderers",
    "Birmingham": "Birmingham City",
    "Coventry": "Coventry City",
    "Wigan": "Wigan Athletic",
    "Charlton": "Charlton Athletic",
    "QPR": "Queens Park Rangers",
    "Oldham": "Oldham Athletic",
}


def standardize_club(name: str) -> str:
    name = str(name).strip()
    return CLUB_ALIASES.get(name, name)


def season_label(start_year: int) -> str:
    """2023 -> '2023-24'"""
    return f"{start_year}-{str(start_year + 1)[-2:]}"