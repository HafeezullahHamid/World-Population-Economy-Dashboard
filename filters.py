"""
filters.py - data loading, cleaning and filtering logic (no Streamlit code here).

Everything is written so that a different dataset can be dropped in:
column roles (date / numeric / categorical / text) are detected automatically
by `detect_columns`, and `apply_filters` only uses what it is given.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

CONTINENT_NAMES = {
    "AF": "Africa", "AN": "Antarctica", "AS": "Asia", "EU": "Europe",
    "NA": "North America", "OC": "Oceania", "SA": "South America",
}


# --------------------------------------------------------------------------
# 1. LOADING + CLEANING
# --------------------------------------------------------------------------
def load_raw(data_dir: Path = DATA_DIR) -> dict:
    """Read the four original files exactly as downloaded."""
    return {
        "population": pd.read_csv(data_dir / "population.csv"),
        "gdp": pd.read_csv(data_dir / "gdp.csv"),
        "inflation": pd.read_csv(data_dir / "inflation-consumer.csv"),
        # keep_default_na=False: otherwise pandas reads the continent code "NA"
        # (North America) as a missing value! Only truly empty cells are NaN.
        "codes": pd.read_csv(
            data_dir / "country-codes.csv", keep_default_na=False,
            na_values=[""], low_memory=False,
        ),
    }


def clean_data(raw: dict) -> pd.DataFrame:
    """Merge the 4 sources into one tidy country x year table."""
    pop = raw["population"].rename(
        columns={"Country Name": "Country", "Country Code": "Code", "Value": "Population"})
    gdp = raw["gdp"].rename(
        columns={"Country Name": "Country", "Country Code": "Code", "Value": "GDP"})
    inf = raw["inflation"].rename(
        columns={"Country Code": "Code", "Inflation": "Inflation"})

    # -- duplicates + whitespace
    for d in (pop, gdp, inf):
        d.drop_duplicates(inplace=True)
    pop["Country"] = pop["Country"].str.strip()

    # -- country metadata (continent, region, ...)
    codes = raw["codes"]
    meta = pd.DataFrame({
        "Code": codes["ISO3166-1-Alpha-3"],
        "Continent": codes["Continent"].map(CONTINENT_NAMES),
        "Region": codes["Region Name"],
        "Subregion": codes["Sub-region Name"],
        "Capital": codes["Capital"],
        "Languages": codes["Languages"].str.split(",").str[0],
        "Currency": codes["ISO4217-currency_name"],
        "Least Developed": np.where(codes["Least Developed Countries (LDC)"].notna(), "Yes", "No"),
        "Landlocked": np.where(codes["Land Locked Developing Countries (LLDC)"].notna(), "Yes", "No"),
    }).dropna(subset=["Code"]).drop_duplicates("Code")

    # -- inner join with metadata removes the World Bank aggregates
    #    ("World", "High income", "Arab World", ...) which are NOT countries
    df = pop.merge(meta, on="Code", how="inner")
    df = df.merge(gdp[["Code", "Year", "GDP"]], on=["Code", "Year"], how="left")
    df = df.merge(inf[["Code", "Year", "Inflation"]], on=["Code", "Year"], how="left")

    df["Year"] = df["Year"].astype(int)
    df = df.sort_values(["Code", "Year"]).reset_index(drop=True)

    # -- missing values: fill small GDP gaps *inside* a country's series only
    df["GDP"] = df.groupby("Code")["GDP"].transform(
        lambda s: s.interpolate(limit=2, limit_area="inside"))
    for col in ["Continent", "Region", "Subregion"]:
        df[col] = df[col].fillna("Unknown")
    df["Capital"] = df["Capital"].fillna("Unknown")
    df["Languages"] = df["Languages"].fillna("Unknown")
    df["Currency"] = df["Currency"].fillna("Unknown")

    # -- feature engineering
    g = df.groupby("Code")
    df["GDP per Capita"] = df["GDP"] / df["Population"]
    df["Pop Growth %"] = g["Population"].pct_change() * 100
    df["Pop Change"] = g["Population"].diff()
    df["GDP Growth %"] = g["GDP"].pct_change() * 100

    # static per-country groups (based on latest available value)
    last_gdppc = (df.dropna(subset=["GDP per Capita"]).groupby("Code")["GDP per Capita"].last())
    last_pop = g["Population"].last()
    income = pd.cut(last_gdppc, [-np.inf, 1200, 4500, 14000, np.inf],
                    labels=["Low", "Lower-middle", "Upper-middle", "High"]).astype(str)
    size = pd.cut(last_pop, [-np.inf, 5e6, 5e7, 2e8, np.inf],
                  labels=["Small (<5M)", "Medium (5-50M)", "Large (50-200M)", "Giant (>200M)"]).astype(str)
    df["Income Group"] = df["Code"].map(income).fillna("Unknown")
    df["Size Class"] = df["Code"].map(size)

    df = df.replace([np.inf, -np.inf], np.nan)
    cols = ["Country", "Code", "Year", "Continent", "Region", "Subregion", "Income Group",
            "Size Class", "Least Developed", "Landlocked", "Capital", "Languages", "Currency",
            "Population", "Pop Growth %", "Pop Change", "GDP", "GDP per Capita",
            "GDP Growth %", "Inflation"]
    return df[cols]


def load_data() -> pd.DataFrame:
    return clean_data(load_raw())


# --------------------------------------------------------------------------
# 2. COLUMN DETECTION (makes the app dataset-agnostic)
# --------------------------------------------------------------------------
def detect_columns(df: pd.DataFrame, max_categories: int = 30) -> dict:
    date_col = None
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) or str(c).lower() in ("year", "date"):
            date_col = c
            break
    numeric = [c for c in df.select_dtypes("number").columns if c != date_col]
    objs = list(df.select_dtypes(include=["object", "string", "category"]).columns)
    categorical = [c for c in objs if df[c].nunique() <= max_categories]
    text = [c for c in objs if c not in categorical or c in ("Country", "Capital")]
    id_col = next((c for c in objs if str(c).lower() in ("country", "name", "id")), None)
    id_col = id_col or (objs[0] if objs else None)
    return {"date": date_col, "numeric": numeric, "categorical": categorical,
            "text": text, "id": id_col}


# --------------------------------------------------------------------------
# 3. FILTERING
# --------------------------------------------------------------------------
def apply_filters(df, cols, *, date_range=None, cat_col=None, cat_values=None,
                  multi_values=None, num_col=None, num_range=None, search=""):
    """Apply every sidebar filter. Each argument is optional / ignorable."""
    out = df
    if cols["date"] and date_range:
        out = out[out[cols["date"]].between(date_range[0], date_range[1])]
    if cat_col and cat_values:
        out = out[out[cat_col].isin(cat_values)]
    if cols["id"] and multi_values:
        out = out[out[cols["id"]].isin(multi_values)]
    if num_col and num_range:
        full_lo, full_hi = df[num_col].min(), df[num_col].max()
        if num_range[0] > full_lo or num_range[1] < full_hi:  # only if narrowed
            out = out[out[num_col].between(num_range[0], num_range[1])]
    if search and search.strip():
        s = search.strip().lower()
        mask = pd.Series(False, index=out.index)
        for c in cols["text"]:
            mask |= out[c].astype(str).str.lower().str.contains(s, regex=False, na=False)
        out = out[mask]
    return out


def snapshot(df, cols):
    """Rows of the most recent date in the (filtered) data."""
    if cols["date"] is None or df.empty:
        return df
    return df[df[cols["date"]] == df[cols["date"]].max()]


def human(n):
    """1_234_567 -> '1.23M'"""
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "n/a"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return f"{n:,.0f}"
