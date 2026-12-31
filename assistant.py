"""
assistant.py - Data-grounded Dashboard Assistant (no Streamlit UI code here).

Answers questions about the live filtered dataset, full dataset, KPIs, charts,
correlations, country/region comparisons, data cleaning, and documented findings
using deterministic Pandas/NumPy calculations. Never fabricates figures.
"""
import re

import numpy as np
import pandas as pd

from filters import human, snapshot

COUNTRY_ALIASES = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "america": "United States",
    "uk": "United Kingdom",
    "britain": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "uae": "United Arab Emirates",
    "emirates": "United Arab Emirates",
    "russia": "Russian Federation",
    "south korea": "Korea, Rep.",
    "republic of korea": "Korea, Rep.",
    "north korea": "Korea, Dem. People's Rep.",
    "dprk": "Korea, Dem. People's Rep.",
    "iran": "Iran, Islamic Rep.",
    "egypt": "Egypt, Arab Rep.",
    "syria": "Syrian Arab Republic",
    "turkey": "Turkiye",
    "türkiye": "Turkiye",
    "venezuela": "Venezuela, RB",
    "vietnam": "Viet Nam",
    "yemen": "Yemen, Rep.",
    "bahamas": "Bahamas, The",
    "gambia": "Gambia, The",
    "dr congo": "Congo, Dem. Rep.",
    "drc": "Congo, Dem. Rep.",
    "democratic republic of congo": "Congo, Dem. Rep.",
    "democratic republic of the congo": "Congo, Dem. Rep.",
    "congo": "Congo, Rep.",
    "hong kong": "Hong Kong SAR, China",
    "macao": "Macao SAR, China",
    "macau": "Macao SAR, China",
    "slovakia": "Slovak Republic",
    "kyrgyzstan": "Kyrgyz Republic",
    "micronesia": "Micronesia, Fed. Sts.",
    "somalia": "Somalia, Fed. Rep.",
}

METRIC_PATTERNS = [
    ("GDP per Capita", [r"\bgdp\s*per\s*capita\b", r"\bper\s*capita\b", r"\brichest\b", r"\bpoorest\b", r"\bwealth(?:iest)?\b"]),
    ("GDP Growth %", [r"\bgdp\s*growth\b", r"\beconomic\s*growth\b"]),
    ("Pop Growth %", [r"\bpop(?:ulation)?\s*growth\b", r"\bgrowth\s*rate\b", r"\bfastest\s*growing\b", r"\bslowest\s*growing\b"]),
    ("Pop Change", [r"\bpop(?:ulation)?\s*change\b", r"\bpeople\s*added\b"]),
    ("Population", [r"\bpopulation\b", r"\bpop\b", r"\bpeople\b", r"\binhabitants\b", r"\bmost\s*populous\b", r"\blargest\s*population\b"]),
    ("GDP", [r"\bgdp\b", r"\beconom(?:y|ies)\b", r"\beconomic\s*output\b"]),
    ("Inflation", [r"\binflation\b", r"\bcpi\b", r"\bhyperinflation\b", r"\bconsumer\s*prices?\b"]),
]

UNAVAILABLE_TOPICS = {
    "unemployment": "unemployment rate",
    "literacy": "literacy rate",
    "life expectancy": "life expectancy",
    "mortality": "mortality rate",
    "birth rate": "birth rate",
    "death rate": "death rate",
    "fertility": "fertility rate",
    "poverty": "poverty rate",
    "gini": "Gini / income inequality",
    "co2": "CO2 / carbon emissions",
    "emission": "carbon emissions",
    "debt": "public/external debt",
    "interest rate": "interest rates",
    "exchange rate": "exchange rates",
    "area": "land area",
    "density": "population density",
    "education": "education spending/attainment",
    "health": "healthcare metrics",
    "tourism": "tourism data",
    "export": "exports",
    "import": "imports",
    "trade": "trade balance",
    "migration": "net migration figures",
    "forecast": "future forecasts/projections",
    "predict": "future predictions",
    "projection": "future projections",
}

CHART_GUIDE = {
    "pie": "Donut/pie chart showing each category's share of Population or GDP in the latest selected year.",
    "count": "Horizontal bar chart counting how many countries fall into each category (optionally split by a second category).",
    "line": "Time-series line chart tracking a numeric measure over years for the top N countries.",
    "area": "Stacked area chart showing cumulative Population or GDP over time split by category.",
    "bar": "Horizontal bar chart ranking the top or bottom N countries for any numeric measure in the latest selected year.",
    "histogram": "Histogram with KDE curve showing the distribution of a numeric measure across countries in the latest selected year (optional log scale; clipped at 99th percentile).",
    "box": "Box plot comparing a numeric measure across categories over all selected years, with Y-axis capped at the 1st-99th percentile so extreme outliers do not squash the boxes.",
    "violin": "Violin plot showing distribution density and quartiles across categories (filtered to 1st-99th percentile).",
    "scatter": "Scatter plot comparing any two numeric measures in the latest selected year, coloured by category (optional log X-axis).",
    "heatmap": "Correlation matrix across all numeric columns using either Spearman (rank-based) or Pearson (linear) correlation.",
    "bubble": "Bonus scatter plot using log X-axis and bubble size scaled by Population or GDP in the latest selected year.",
    "pair": "Bonus Seaborn pair plot (corner grid) comparing 2+ selected numeric features across countries in the latest selected year.",
}


def default_state() -> dict:
    return {
        "last_countries": [],
        "last_metric": None,
        "last_category": None,
        "last_year": None,
        "last_intent": None,
        "last_order": "highest",
        "last_n": 5,
    }


def _fmt_val(metric: str, val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    if metric in ("Population", "Pop Change"):
        return human(val)
    if metric == "GDP":
        return f"${human(val)}"
    if metric == "GDP per Capita":
        return f"${val:,.0f}"
    if metric in ("Pop Growth %", "GDP Growth %", "Inflation"):
        return f"{val:.2f}%"
    return f"{val:,.2f}"


def _extract_years(q: str, dmin: int, dmax: int):
    years = [int(y) for y in re.findall(r"\b(1[0-9]{3}|2[0-9]{3})\b", q)]
    out_of_range = [y for y in years if y < dmin or y > dmax]
    valid = [y for y in years if dmin <= y <= dmax]
    return valid, out_of_range


def _extract_metrics(q: str, available_num: list) -> list:
    ql = q.lower()
    found = []
    for metric, patterns in METRIC_PATTERNS:
        if metric not in available_num:
            continue
        for pat in patterns:
            if re.search(pat, ql):
                if metric not in found:
                    found.append(metric)
                break
    return found


def _extract_countries(q: str, all_countries: list) -> tuple[list, str]:
    """Match exact country names & aliases, returning (countries, text_without_countries)."""
    ql = q.lower()
    matches = []

    candidates = []
    for c in all_countries:
        candidates.append((c.lower(), c))
    for alias, canonical in COUNTRY_ALIASES.items():
        if canonical in all_countries:
            candidates.append((alias, canonical))

    # Longest match first prevents partial collisions like "Congo" vs "Congo, Dem. Rep."
    candidates.sort(key=lambda x: len(x[0]), reverse=True)
    occupied = []
    for needle, canonical in candidates:
        pat = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
        for m in re.finditer(pat, ql):
            span = (m.start(), m.end())
            if any(not (span[1] <= s or span[0] >= e) for s, e in occupied):
                continue
            occupied.append(span)
            matches.append((span[0], canonical))

    matches.sort(key=lambda x: x[0])
    ordered_countries = []
    for _, c in matches:
        if c not in ordered_countries:
            ordered_countries.append(c)

    # Mask matched spans so "South Africa" does not also trigger "Africa"
    masked = list(ql)
    for s, e in occupied:
        for i in range(s, e):
            masked[i] = " "
    return ordered_countries, "".join(masked)


def _extract_category_filter(masked_q: str, df: pd.DataFrame, cat_cols: list):
    """Find a categorical column + value mentioned in the query, or a group-by column."""
    group_by_col = None
    for col in cat_cols:
        if re.search(r"\bby\s+" + re.escape(col.lower()) + r"\b", masked_q):
            group_by_col = col
            break
    if not group_by_col:
        for col in cat_cols:
            if re.search(r"(?<!\w)" + re.escape(col.lower()) + r"s?(?!\w)", masked_q):
                group_by_col = col
                break

    # Match specific categorical values (longest first, skipping ambiguous Yes/No/Unknown)
    value_candidates = []
    for col in cat_cols:
        for val in df[col].dropna().unique():
            v_str = str(val)
            if v_str in ("Yes", "No", "Unknown"):
                continue
            value_candidates.append((len(v_str), col, v_str))
    value_candidates.sort(key=lambda x: x[0], reverse=True)

    for _, col, val in value_candidates:
        pat = r"(?<!\w)" + re.escape(val.lower()) + r"(?!\w)"
        if re.search(pat, masked_q):
            return (col, val), group_by_col

    if re.search(r"\blandlocked\b", masked_q) and "Landlocked" in cat_cols:
        return ("Landlocked", "Yes"), group_by_col
    if re.search(r"\b(?:ldc|least developed)\b", masked_q) and "Least Developed" in cat_cols:
        return ("Least Developed", "Yes"), group_by_col
    for inc in ("Low", "Lower-middle", "Upper-middle", "High"):
        if re.search(r"\b" + re.escape(inc.lower()) + r"\s*income\b", masked_q) and "Income Group" in cat_cols:
            return ("Income Group", inc), group_by_col

    return None, group_by_col


def _extract_top_n(ql: str, default: int = 5) -> tuple[int, bool]:
    m = re.search(r"\b(?:top|bottom|highest|lowest|first|last)\s+(\d{1,2})\b", ql)
    if m:
        return max(1, min(20, int(m.group(1)))), True
    m2 = re.search(r"\b(\d{1,2})\s+(?:countries|nations|highest|lowest|richest|poorest|largest|smallest)\b", ql)
    if m2:
        return max(1, min(20, int(m2.group(1)))), True
    return default, False


def _filter_note(fdf: pd.DataFrame, df: pd.DataFrame, cols: dict) -> str:
    if len(fdf) == len(df):
        return ""
    y0, y1 = int(fdf[cols["date"]].min()), int(fdf[cols["date"]].max())
    return (
        f"\n\n*Active filter scope: {len(fdf):,} of {len(df):,} rows, "
        f"{fdf[cols['id']].nunique():,} countries, years {y0}-{y1}.*"
    )


def _describe_active_filters(context: dict) -> str:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    fs = context["filters_state"]
    dmin, dmax = int(df[cols["date"]].min()), int(df[cols["date"]].max())
    parts = []
    yr = fs["date_range"]
    if yr != (dmin, dmax):
        parts.append(f"- **Year range:** {yr[0]} to {yr[1]} (full dataset is {dmin}-{dmax})")
    else:
        parts.append(f"- **Year range:** {yr[0]} to {yr[1]} (all years)")
    if fs["cat_values"]:
        parts.append(f"- **{fs['cat_col']}:** {', '.join(map(str, fs['cat_values']))}")
    if fs["multi_values"]:
        parts.append(f"- **Selected countries:** {', '.join(fs['multi_values'])}")
    lo, hi = float(df[fs["num_col"]].min()), float(df[fs["num_col"]].max())
    nr = fs["num_range"]
    if nr[0] > lo or nr[1] < hi:
        parts.append(f"- **{fs['num_col']} range:** {_fmt_val(fs['num_col'], nr[0])} to {_fmt_val(fs['num_col'], nr[1])}")
    if fs["search"].strip():
        parts.append(f"- **Search query:** `{fs['search'].strip()}`")

    status = "No narrowing filters active (showing full dataset)." if len(fdf) == len(df) else "Custom filters are active."
    return (
        f"**Current Dashboard Scope** ({status})\n"
        + "\n".join(parts)
        + f"\n- **Matching records:** {len(fdf):,} of {len(df):,} rows across **{fdf[cols['id']].nunique():,}** countries."
    )


def _answer_kpi_summary(context: dict) -> str:
    df, fdf, snap, cols = context["df"], context["fdf"], context["snap"], context["cols"]
    idc, date_col = cols["id"], cols["date"]
    latest = int(snap[date_col].max())
    total_pop = human(snap["Population"].sum()) if "Population" in snap else "n/a"
    avg_growth = fdf["Pop Growth %"].mean() if "Pop Growth %" in fdf else np.nan
    growth_str = f"{avg_growth:.2f}% / yr" if pd.notna(avg_growth) else "n/a"

    g = snap.dropna(subset=["GDP per Capita"]) if "GDP per Capita" in snap else snap.iloc[0:0]
    avg_gdppc = f"${g['GDP per Capita'].mean():,.0f}" if len(g) else "n/a"
    if len(g):
        hi_r = g.loc[g["GDP per Capita"].idxmax()]
        lo_r = g.loc[g["GDP per Capita"].idxmin()]
        hi_str = f"{hi_r[idc]} (${hi_r['GDP per Capita']:,.0f})"
        lo_str = f"{lo_r[idc]} (${lo_r['GDP per Capita']:,.0f})"
    else:
        hi_str = lo_str = "n/a"

    gr = snap.dropna(subset=["Pop Growth %"]) if "Pop Growth %" in snap else snap.iloc[0:0]
    if len(gr):
        fast = gr.loc[gr["Pop Growth %"].idxmax()]
        fast_str = f"{fast[idc]} ({fast['Pop Growth %']:.2f}%)"
    else:
        fast_str = "n/a"

    return (
        f"**Current Dashboard Summary (latest year in view: {latest})**\n"
        f"- **Records / Countries:** {len(fdf):,} rows across {fdf[idc].nunique():,} countries\n"
        f"- **Total population ({latest}):** {total_pop}\n"
        f"- **Avg population growth (selected years):** {growth_str}\n"
        f"- **Avg GDP per capita ({latest}):** {avg_gdppc}\n"
        f"- **Highest GDP per capita ({latest}):** {hi_str}\n"
        f"- **Lowest GDP per capita ({latest}):** {lo_str}\n"
        f"- **Fastest growing ({latest}):** {fast_str}"
        + _filter_note(fdf, df, cols)
    )


def _answer_report_insights(context: dict) -> str:
    df, fdf, snap, cols = context["df"], context["fdf"], context["snap"], context["cols"]
    date_col = cols["date"]
    y0, y1 = int(fdf[date_col].min()), int(fdf[date_col].max())

    pop_first = fdf[fdf[date_col] == y0]["Population"].sum()
    pop_last = snap["Population"].sum()
    lines = [f"**Live Analytical Summary ({y0}-{y1}, {fdf[cols['id']].nunique()} countries)**"]
    lines.append(f"- **Population change:** {human(pop_first)} ({y0}) to {human(pop_last)} ({y1}).")

    if "Continent" in snap and pop_last > 0:
        shares = (snap.groupby("Continent")["Population"].sum() / pop_last * 100).sort_values(ascending=False)
        top_shares = ", ".join(f"{k} ({v:.1f}%)" for k, v in shares.head(3).items())
        lines.append(f"- **Population share in {y1}:** {top_shares}.")

    if y1 > y0 and "Continent" in fdf:
        p0 = fdf[fdf[date_col] == y0].groupby("Continent")["Population"].sum()
        p1 = snap.groupby("Continent")["Population"].sum()
        mult = (p1 / p0).dropna().sort_values(ascending=False)
        if not mult.empty:
            lines.append(
                f"- **Fastest vs slowest continent growth ({y0}-{y1}):** "
                f"{mult.index[0]} ({mult.iloc[0]:.1f}x) vs {mult.index[-1]} ({mult.iloc[-1]:.1f}x)."
            )

    corr_df = fdf[["GDP per Capita", "Pop Growth %"]].dropna()
    if len(corr_df) >= 3:
        sp = corr_df.corr(method="spearman").iloc[0, 1]
        lines.append(f"- **Wealth vs growth correlation:** Spearman r = {sp:.2f} (across {len(corr_df):,} country-year rows).")

    if "Inflation" in fdf and "Continent" in fdf:
        inf_med = fdf.groupby("Continent")["Inflation"].median().dropna().sort_values(ascending=False)
        if not inf_med.empty:
            lines.append(
                f"- **Median inflation by continent ({y0}-{y1}):** "
                f"highest in {inf_med.index[0]} ({inf_med.iloc[0]:.1f}%), "
                f"lowest in {inf_med.index[-1]} ({inf_med.iloc[-1]:.1f}%)."
            )

    lines.append(
        "\n*Project limitations noted in the report: GDP is in current (not inflation-adjusted) US$, "
        "and Income Group uses fixed latest-GDP-per-capita thresholds rather than official World Bank annual tiers.*"
    )
    return "\n".join(lines) + _filter_note(fdf, df, cols)


def _answer_dataset_info(context: dict) -> str:
    df, cols = context["df"], context["cols"]
    y0, y1 = int(df[cols["date"]].min()), int(df[cols["date"]].max())
    return (
        f"**Dataset & Cleaning Overview**\n"
        f"- **Sources:** 4 World Bank / UN CSVs (`population.csv`, `gdp.csv`, `inflation-consumer.csv`, `country-codes.csv`) merged on country code and year.\n"
        f"- **Dimensions:** {len(df):,} rows × {df.shape[1]} columns covering **{df[cols['id']].nunique()}** countries from **{y0} to {y1}**.\n"
        f"- **Numeric columns ({len(cols['numeric'])}):** {', '.join(cols['numeric'])}.\n"
        f"- **Categorical columns ({len(cols['categorical'])}):** {', '.join(cols['categorical'])}.\n"
        f"- **Text / ID columns:** {', '.join(cols['text'])}.\n"
        f"- **Data cleaning (`filters.py`):** Removed World Bank regional/income aggregates (265 → 215 entities); fixed North America (`NA`) being parsed as missing; "
        f"interpolated short internal GDP gaps (max 2 years) while leaving real gaps as `NaN`; kept genuine hyperinflation outliers."
    )


def _answer_charts_info(ql: str, context: dict) -> str:
    cs = context["chart_state"]
    snap, cols = context["snap"], context["cols"]
    latest = int(snap[cols["date"]].max())

    specific = {
        "pie": ("pie", f"Currently set to **Share of {cs['pie_val']} by {cs['pie_cat']}** ({latest})."),
        "donut": ("pie", f"Currently set to **Share of {cs['pie_val']} by {cs['pie_cat']}** ({latest})."),
        "count": ("count", f"Currently set to **Countries by {cs['cnt_cat']}**" + (f" split by **{cs['cnt_hue']}**" if cs["cnt_hue"] != "None" else "") + f" ({latest})."),
        "line": ("line", f"Currently set to **Top {cs['ln_n']} countries by {cs['ln_m']}** over time."),
        "area": ("area", f"Currently set to **Cumulative {cs['ar_m']} by {cs['ar_c']}** over time."),
        "bar": ("bar", f"Currently set to **{cs['br_o']} {cs['br_n']} countries by {cs['br_m']}** ({latest})."),
        "histogram": ("histogram", f"Currently set to **Distribution of {cs['hs_m']}** ({cs['hs_b']} bins, log scale={'on' if cs['hs_l'] else 'off'}, {latest})."),
        "box": ("box", f"Currently set to **{cs['bx_m']} by {cs['bx_c']}** across selected years."),
        "violin": ("violin", f"Currently set to **Density of {cs['vi_m']} by {cs['vi_c']}** across selected years."),
        "scatter": ("scatter", f"Currently set to **{cs['sc_y']} vs {cs['sc_x']}** coloured by **{cs['sc_h']}** (log X={'on' if cs['sc_lx'] else 'off'}, {latest})."),
        "heatmap": ("heatmap", f"Currently set to **{cs['hm'].title()} correlation** across numeric columns."),
        "correlation": ("heatmap", f"Currently set to **{cs['hm'].title()} correlation** across numeric columns."),
        "bubble": ("bubble", f"Currently set to **{cs['bb_y']} vs {cs['bb_x']}** (bubble size = **{cs['bb_s']}**, colour = **{cs['bb_h']}**, {latest})."),
        "pair": ("pair", "Bonus matrix plotting pairwise relationships for 2+ chosen numeric columns."),
    }

    for key, (guide_key, current_line) in specific.items():
        if re.search(r"\b" + re.escape(key), ql):
            extra = ""
            if guide_key == "pie":
                s = snap.dropna(subset=[cs["pie_val"]]).groupby(cs["pie_cat"])[cs["pie_val"]].sum().sort_values(ascending=False)
                if not s.empty and s.sum() > 0:
                    top_str = ", ".join(f"{k}: {v / s.sum() * 100:.1f}%" for k, v in s.head(3).items())
                    extra = f"\n- **Top shares:** {top_str}."
            elif guide_key == "bar":
                b = snap.dropna(subset=[cs["br_m"]]).sort_values(cs["br_m"], ascending=(cs["br_o"] == "Lowest")).head(3)
                if not b.empty:
                    top_str = ", ".join(f"{r[cols['id']]} ({_fmt_val(cs['br_m'], r[cs['br_m']])})" for _, r in b.iterrows())
                    extra = f"\n- **Leading items:** {top_str}."
            return f"**{guide_key.title()} Chart**\n- {CHART_GUIDE[guide_key]}\n- {current_line}{extra}"

    lines = ["**Available Dashboard Charts & Features**"]
    lines.append("- **1. Composition:** Pie chart & Count plot (latest year snapshot)")
    lines.append("- **2. Trends over time:** Line chart & Stacked area chart")
    lines.append("- **3. Comparisons & distributions:** Bar chart, Histogram, Box plot & Violin plot")
    lines.append("- **4. Relationships:** Scatter plot & Correlation heatmap (Spearman/Pearson)")
    lines.append("- **5. Bonus charts:** Bubble chart & Pair plot")
    lines.append("- **Other features:** 6 linked sidebar filters, reset button, CSV export, and filtered data table.")
    return "\n".join(lines)


def _answer_correlation(metrics: list, ql: str, context: dict, state: dict) -> tuple[str, dict]:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    method = "pearson" if "pearson" in ql else "spearman"

    if len(metrics) == 1 and state.get("last_metric") and state["last_metric"] != metrics[0]:
        metrics = [state["last_metric"], metrics[0]]

    if len(metrics) >= 2:
        x, y = metrics[0], metrics[1]
        sub = fdf[[x, y]].dropna()
        if len(sub) < 3:
            return f"Not enough paired non-missing observations ({len(sub)}) in the current filter to compute correlation between **{x}** and **{y}**.", state
        sp = sub[[x, y]].corr(method="spearman").iloc[0, 1]
        pe = sub[[x, y]].corr(method="pearson").iloc[0, 1]
        state["last_intent"] = "correlation"
        state["last_metric"] = y
        return (
            f"**Correlation between {x} and {y}** (n = {len(sub):,} rows):\n"
            f"- **Spearman (rank):** {sp:.3f}\n"
            f"- **Pearson (linear):** {pe:.3f}"
            + _filter_note(fdf, df, cols)
        ), state

    num_df = fdf[cols["numeric"]].dropna(axis=1, how="all")
    if len(num_df) < 3 or num_df.shape[1] < 2:
        return "Not enough numeric data in the current view to compute correlations.", state
    corr = num_df.corr(method=method)
    pairs = []
    cols_list = list(corr.columns)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            val = corr.iloc[i, j]
            if pd.notna(val):
                pairs.append((val, cols_list[i], cols_list[j]))
    pairs.sort(key=lambda t: abs(t[0]), reverse=True)
    top_lines = "\n".join(f"- **{a}** vs **{b}**: {v:.2f}" for v, a, b in pairs[:5])
    state["last_intent"] = "correlation"
    return (
        f"**Strongest {method.title()} correlations in current view:**\n{top_lines}"
        + _filter_note(fdf, df, cols)
    ), state


def _answer_missing_or_outliers(ql: str, metrics: list, context: dict) -> str:
    df, fdf, snap, cols = context["df"], context["fdf"], context["snap"], context["cols"]
    latest = int(snap[cols["date"]].max())
    if any(w in ql for w in ("outlier", "hyperinflation", "extreme", "spike")):
        metric = metrics[0] if metrics else ("Inflation" if "Inflation" in cols["numeric"] else cols["numeric"][0])
        s = fdf.dropna(subset=[metric])
        if s.empty:
            return f"No non-missing values for **{metric}** in the current filter."
        top = s.sort_values(metric, ascending=False).head(5)
        lines = "\n".join(
            f"- **{r[cols['id']]} ({int(r[cols['date']])}):** {_fmt_val(metric, r[metric])}"
            for _, r in top.iterrows()
        )
        return (
            f"**Highest {metric} records in current view:**\n{lines}\n\n"
            "Note: Extreme values (like hyperinflation) are real World Bank figures, so they remain in the dataset; "
            "box and violin plots cap the Y-axis at the 1st-99th percentile for readability."
            + _filter_note(fdf, df, cols)
        )

    miss_counts = fdf[cols["numeric"]].isna().sum()
    miss_lines = "\n".join(
        f"- **{c}:** {int(miss_counts[c]):,} missing ({miss_counts[c] / len(fdf) * 100:.1f}%)"
        for c in cols["numeric"]
    )
    return (
        f"**Missing Values in Current View ({len(fdf):,} rows, latest year {latest})**\n"
        f"{miss_lines}\n\n"
        "Missing `GDP` and `Inflation` values reflect unreported World Bank series (only internal GDP gaps up to 2 years are interpolated). "
        "`Pop Growth %`, `Pop Change`, and `GDP Growth %` are naturally missing in each country's earliest year (1960)."
    )


def _country_summary(country: str, target_year: int | None, focus_metric: str | None, context: dict) -> str:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    idc, date_col = cols["id"], cols["date"]

    sub = fdf[fdf[idc] == country].sort_values(date_col)
    filtered_out = False
    if sub.empty:
        sub = df[df[idc] == country].sort_values(date_col)
        if sub.empty:
            return f"**{country}** was not found in the dataset."
        filtered_out = True

    if target_year is not None:
        row_df = sub[sub[date_col] == target_year]
        if row_df.empty:
            return f"No data for **{country}** in **{target_year}** (available years in view: {int(sub[date_col].min())}-{int(sub[date_col].max())})."
        row = row_df.iloc[0]
        yr_used = target_year
    else:
        row = sub.iloc[-1]
        yr_used = int(row[date_col])

    y0, y1 = int(sub[date_col].min()), int(sub[date_col].max())
    notice = ""
    if filtered_out:
        notice = (
            f"\n*Note: **{country}** is excluded by your current sidebar filters, "
            f"so the figures below come from the full dataset.*\n"
        )

    if focus_metric and focus_metric in sub.columns:
        val_str = _fmt_val(focus_metric, row[focus_metric])
        extra = ""
        if target_year is None and len(sub) > 1:
            valid = sub.dropna(subset=[focus_metric])
            if len(valid) >= 2:
                v0, v1 = valid.iloc[0], valid.iloc[-1]
                extra = f" (from **{_fmt_val(focus_metric, v0[focus_metric])}** in {int(v0[date_col])} to **{_fmt_val(focus_metric, v1[focus_metric])}** in {int(v1[date_col])})"
        if pd.isna(row[focus_metric]):
            return f"{notice}**{country} ({yr_used}) — {focus_metric}:** Data is not reported (`NaN`) in the World Bank source for this year.{extra}"
        return f"{notice}**{country} ({yr_used}) — {focus_metric}:** **{val_str}**{extra}."

    pop_trend = ""
    valid_pop = sub.dropna(subset=["Population"])
    if len(valid_pop) >= 2 and target_year is None:
        p0, p1 = valid_pop.iloc[0], valid_pop.iloc[-1]
        ratio = p1["Population"] / p0["Population"] if p0["Population"] > 0 else np.nan
        pop_trend = f" ({human(p0['Population'])} in {int(p0[date_col])} → {ratio:.2f}x)" if pd.notna(ratio) else ""

    return (
        f"**{country}** ({row['Continent']} · {row['Subregion']}){notice}\n"
        f"- **Metadata:** Capital: {row['Capital']} | Language: {row['Languages']} | Currency: {row['Currency']} | "
        f"Income Group: {row['Income Group']} | Size Class: {row['Size Class']}\n"
        f"- **Stats in {yr_used}:**\n"
        f"  - **Population:** {_fmt_val('Population', row['Population'])}{pop_trend}\n"
        f"  - **Pop Growth %:** {_fmt_val('Pop Growth %', row['Pop Growth %'])}\n"
        f"  - **GDP:** {_fmt_val('GDP', row['GDP'])}\n"
        f"  - **GDP per Capita:** {_fmt_val('GDP per Capita', row['GDP per Capita'])}\n"
        f"  - **GDP Growth %:** {_fmt_val('GDP Growth %', row['GDP Growth %'])}\n"
        f"  - **Inflation:** {_fmt_val('Inflation', row['Inflation'])}\n"
        f"- **Years covered ({'full dataset' if filtered_out else 'current view'}):** {y0}-{y1}"
    )


def _answer_compare(countries: list, target_year: int | None, metric: str | None, context: dict) -> str:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    idc, date_col = cols["id"], cols["date"]
    use_df = fdf if all(c in fdf[idc].values for c in countries) else df
    filtered_note = "" if use_df is fdf else "\n*Note: At least one country is excluded by active filters, so full dataset figures are shown.*\n"

    sub = use_df[use_df[idc].isin(countries)]
    yr = target_year if target_year is not None else int(sub[date_col].max())
    yr_df = sub[sub[date_col] == yr].set_index(idc)
    if yr_df.empty:
        return f"No records available for {', '.join(countries)} in {yr}."

    metrics_to_show = [metric] if metric else [m for m in ("Population", "Pop Growth %", "GDP", "GDP per Capita", "Inflation") if m in use_df.columns]
    lines = [f"**Comparison in {yr}: {' vs '.join(countries)}**{filtered_note}"]
    for m in metrics_to_show:
        vals = []
        for c in countries:
            v = yr_df.loc[c, m] if c in yr_df.index else np.nan
            vals.append(f"{c}: **{_fmt_val(m, v)}**")
        lines.append(f"- **{m}:** " + " | ".join(vals))
    return "\n".join(lines)


def _answer_ranking(metric: str, ascending: bool, n: int, target_year: int | None,
                    cat_filter: tuple | None, group_by_col: str | None, context: dict) -> str:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    idc, date_col = cols["id"], cols["date"]

    work = fdf
    scope_desc = ""
    if cat_filter:
        c_col, c_val = cat_filter
        work = work[work[c_col] == c_val]
        scope_desc = f" in {c_col} = {c_val}"
    if work.empty:
        return f"No rows match{scope_desc} in the current filter."

    if target_year is not None:
        yr_df = work[work[date_col] == target_year]
        yr_used = target_year
    else:
        yr_df = snapshot(work, cols)
        yr_used = int(yr_df[date_col].max()) if not yr_df.empty else None

    if yr_df.empty:
        return f"No data available for {target_year}{scope_desc} in the current filter."

    direction = "Lowest" if ascending else "Highest"

    if group_by_col and group_by_col in yr_df.columns:
        agg = "sum" if metric in ("Population", "GDP", "Pop Change") else "mean"
        grouped = yr_df.dropna(subset=[metric]).groupby(group_by_col)[metric].agg(["count", agg]).sort_values(agg, ascending=ascending)
        if grouped.empty:
            return f"No non-missing **{metric}** data by **{group_by_col}** in {yr_used}."
        agg_label = "Total" if agg == "sum" else "Average"
        rows = "\n".join(
            f"{i}. **{idx}** — {_fmt_val(metric, row[agg])} ({int(row['count'])} countries)"
            for i, (idx, row) in enumerate(grouped.head(n).iterrows(), 1)
        )
        return f"**{direction} {metric} by {group_by_col} ({agg_label}, {yr_used}{scope_desc}):**\n{rows}" + _filter_note(fdf, df, cols)

    ranked = yr_df.dropna(subset=[metric]).sort_values(metric, ascending=ascending).head(n)
    if ranked.empty:
        return f"No non-missing **{metric}** values in {yr_used}{scope_desc}."
    rows = "\n".join(
        f"{i}. **{r[idc]}** — {_fmt_val(metric, r[metric])}"
        for i, (_, r) in enumerate(ranked.iterrows(), 1)
    )
    return f"**{direction} {len(ranked)} by {metric} ({yr_used}{scope_desc}):**\n{rows}" + _filter_note(fdf, df, cols)


def _answer_category_summary(cat_filter: tuple, target_year: int | None, metric: str | None, context: dict) -> str:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    c_col, c_val = cat_filter
    date_col, idc = cols["date"], cols["id"]
    sub = fdf[fdf[c_col] == c_val]
    if sub.empty:
        return f"No records for **{c_col} = {c_val}** in the current filter."
    yr_df = sub[sub[date_col] == target_year] if target_year else snapshot(sub, cols)
    if yr_df.empty:
        return f"No records for **{c_col} = {c_val}** in {target_year}."
    yr = int(yr_df[date_col].max())

    if metric:
        s = yr_df[metric].dropna()
        if s.empty:
            return f"No non-missing **{metric}** values for **{c_col} = {c_val}** in {yr}."
        if metric in ("Population", "GDP", "Pop Change"):
            stat_line = f"Total: **{_fmt_val(metric, s.sum())}** | Average: **{_fmt_val(metric, s.mean())}** | Median: **{_fmt_val(metric, s.median())}**"
        else:
            stat_line = f"Average: **{_fmt_val(metric, s.mean())}** | Median: **{_fmt_val(metric, s.median())}** | Range: {_fmt_val(metric, s.min())} to {_fmt_val(metric, s.max())}"
        top_c = yr_df.dropna(subset=[metric]).sort_values(metric, ascending=False).iloc[0]
        return f"**{c_col} = {c_val} ({yr}, {yr_df[idc].nunique()} countries) — {metric}:**\n- {stat_line}\n- **Highest:** {top_c[idc]} ({_fmt_val(metric, top_c[metric])})" + _filter_note(fdf, df, cols)

    pop_sum = human(yr_df["Population"].sum())
    gdp_sum = f"${human(yr_df['GDP'].sum())}" if yr_df["GDP"].notna().any() else "n/a"
    avg_gdppc = f"${yr_df['GDP per Capita'].mean():,.0f}" if yr_df["GDP per Capita"].notna().any() else "n/a"
    med_inf = f"{yr_df['Inflation'].median():.2f}%" if yr_df["Inflation"].notna().any() else "n/a"
    return (
        f"**{c_col} = {c_val} Summary ({yr})**\n"
        f"- **Countries in view:** {yr_df[idc].nunique():,}\n"
        f"- **Total Population:** {pop_sum}\n"
        f"- **Total GDP:** {gdp_sum}\n"
        f"- **Average GDP per Capita:** {avg_gdppc}\n"
        f"- **Median Inflation:** {med_inf}"
        + _filter_note(fdf, df, cols)
    )


def _answer_compare_categories(c_col: str, vals: list, target_year: int | None, metric: str | None, context: dict) -> str:
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    date_col, idc = cols["date"], cols["id"]
    sub = fdf[fdf[c_col].isin(vals)]
    if sub.empty:
        return f"No records for {', '.join(vals)} in the current filter."
    yr = target_year if target_year is not None else int(sub[date_col].max())
    yr_df = sub[sub[date_col] == yr]
    if yr_df.empty:
        return f"No records for {', '.join(vals)} in {yr}."

    metrics_to_show = [metric] if metric else [m for m in ("Population", "GDP", "GDP per Capita", "Pop Growth %", "Inflation") if m in yr_df.columns]
    lines = [f"**Comparison in {yr} ({c_col}): {' vs '.join(vals)}**"]
    counts = yr_df.groupby(c_col)[idc].nunique()
    lines.append("- **Countries:** " + " | ".join(f"{v}: **{int(counts.get(v, 0))}**" for v in vals))
    for m in metrics_to_show:
        agg = "sum" if m in ("Population", "GDP", "Pop Change") else "mean"
        agg_label = "Total" if agg == "sum" else "Average"
        parts = []
        for v in vals:
            s = yr_df[yr_df[c_col] == v][m].dropna()
            stat = (s.sum() if agg == "sum" else s.mean()) if not s.empty else np.nan
            parts.append(f"{v}: **{_fmt_val(m, stat)}**")
        lines.append(f"- **{m} ({agg_label}):** " + " | ".join(parts))
    return "\n".join(lines) + _filter_note(fdf, df, cols)


def answer_question(question: str, context: dict, state: dict | None = None) -> tuple[str, dict]:
    """Process a natural-language question using live dashboard data and return (reply, new_state)."""
    state = dict(state or default_state())
    q = (question or "").strip()
    if not q:
        return "Please enter a question about the dashboard data, charts, filters, or insights.", state

    ql = q.lower()
    df, fdf, cols = context["df"], context["fdf"], context["cols"]
    dmin, dmax = int(df[cols["date"]].min()), int(df[cols["date"]].max())
    all_countries = sorted(df[cols["id"]].unique())

    # 1. Unavailable / out-of-scope topic check
    for kw, label in UNAVAILABLE_TOPICS.items():
        if re.search(r"\b" + re.escape(kw) + r"\b", ql):
            return (
                f"Data for **{label}** is not available in this dashboard.\n\n"
                f"Available numeric indicators are: **{', '.join(cols['numeric'])}** "
                f"(covering **{dmin}-{dmax}** across **{df[cols['id']].nunique()}** countries), "
                f"along with country metadata (`Continent`, `Region`, `Subregion`, `Income Group`, `Size Class`, `Capital`, `Languages`, `Currency`)."
            ), state

    # 2. Extract years, metrics, countries, categories
    years, out_years = _extract_years(q, dmin, dmax)
    if out_years and not years:
        return (
            f"Data for **{', '.join(map(str, out_years))}** is not available. "
            f"This dataset covers **{dmin} to {dmax}** only."
        ), state

    target_year = years[-1] if len(years) == 1 else None
    metrics = _extract_metrics(q, cols["numeric"])
    countries, masked_q = _extract_countries(q, all_countries)
    cat_filter, group_by_col = _extract_category_filter(masked_q, df, cols["categorical"])
    n_val, explicit_n = _extract_top_n(ql, default=5)

    # 3. Greeting / Help
    if re.match(r"^(hi|hello|hey|help|what can you do)\b", ql):
        return (
            "Hello! I am connected to the live dashboard dataset and active filters. You can ask me about:\n"
            "- **KPIs & summaries:** e.g. *\"Summarize the current view\"* or *\"What is total population?\"*\n"
            "- **Countries & comparisons:** e.g. *\"Tell me about Pakistan\"*, *\"Compare India and China\"*, and follow-ups like *\"What about 2010?\"*\n"
            "- **Rankings:** e.g. *\"Top 5 countries by GDP per capita\"* or *\"Lowest inflation in Europe\"*\n"
            "- **Correlations & outliers:** e.g. *\"Correlation between GDP per capita and pop growth\"* or *\"Show missing data\"*\n"
            "- **Charts, filters & findings:** e.g. *\"What does the pie chart show?\"*, *\"What filters are active?\"*, or *\"Key findings\"*"
        ), state

    # 4. Active filters check
    if re.search(r"\b(active\s+filters?|current\s+filters?|which\s+filters?|what\s+filters?)\b", ql):
        return _describe_active_filters(context), state

    # 5. Charts & dashboard features
    if any(w in ql for w in ("chart", "plot", "graph", "histogram", "heatmap", "violin", "box", "scatter", "bubble", "pie", "donut", "area", "pair", "dashboard feature", "available feature", "what features")):
        if not any(w in ql for w in ("correlation", "correlate", "relationship")):
            return _answer_charts_info(ql, context), state

    # 6. Dataset / cleaning / sources / columns / limitations
    if any(w in ql for w in ("dataset", "data source", "sources", "cleaning", "cleaned", "columns", "numeric features", "limitation", "csv", "how was the data")):
        return _answer_dataset_info(context), state

    # 7. Missing data / outliers
    if any(w in ql for w in ("missing", "nan", "null", "gap", "outlier", "hyperinflation", "extreme")):
        return _answer_missing_or_outliers(ql, metrics, context), state

    # 8. Correlations
    if any(w in ql for w in ("correlat", "relationship", "pearson", "spearman")):
        return _answer_correlation(metrics, ql, context, state)

    # 9. Key findings / report summary
    if any(w in ql for w in ("finding", "insight", "report", "takeaway", "conclusion")):
        return _answer_report_insights(context), state

    # 10. Resolve follow-up context naturally
    has_pronoun = bool(re.search(r"\b(it|its|that country|this country|them|they)\b", ql))
    is_followup = bool(re.match(r"^(what about|how about|and|what is|which|show|top|bottom)\b", ql))

    # Compare countries or categories (including "compare it with X")
    is_compare = bool(re.search(r"\b(compare|comparison|versus|vs\.?|difference between)\b", ql))
    if is_compare:
        if len(countries) == 1 and state["last_countries"]:
            base = [c for c in state["last_countries"] if c != countries[0]]
            if base:
                countries = [base[0], countries[0]]
        if len(countries) >= 2:
            use_metric = metrics[0] if metrics else None
            state["last_countries"] = countries[:2]
            state["last_metric"] = use_metric or state["last_metric"]
            state["last_year"] = target_year
            state["last_intent"] = "compare"
            return _answer_compare(countries, target_year, use_metric, context), state

        # Compare two categorical values in the same column (e.g. "Compare Asia and Europe")
        for c_col in cols["categorical"]:
            found_spans = []
            occupied_cat = []
            for v in sorted(df[c_col].dropna().unique(), key=lambda x: len(str(x)), reverse=True):
                vs = str(v)
                if vs in ("Yes", "No", "Unknown"):
                    continue
                m_cat = re.search(r"(?<!\w)" + re.escape(vs.lower()) + r"(?!\w)", masked_q)
                if m_cat:
                    span = (m_cat.start(), m_cat.end())
                    if not any(not (span[1] <= s or span[0] >= e) for s, e in occupied_cat):
                        occupied_cat.append(span)
                        found_spans.append((span[0], vs))
            if len(found_spans) >= 2:
                found_spans.sort(key=lambda t: t[0])
                state["last_intent"] = "category"
                return _answer_compare_categories(c_col, [v for _, v in found_spans[:3]], target_year, metrics[0] if metrics else None, context), state

    if len(countries) >= 2:
        use_metric = metrics[0] if metrics else None
        state["last_countries"] = countries[:2]
        state["last_metric"] = use_metric or state["last_metric"]
        state["last_year"] = target_year
        state["last_intent"] = "compare"
        return _answer_compare(countries, target_year, use_metric, context), state

    # Country metadata questions (capital, language, currency, continent, income group)
    meta_asked = any(w in ql for w in ("capital", "language", "currency", "continent", "region", "subregion", "income group", "landlocked"))

    # Bind single country (direct or follow-up)
    if len(countries) == 1:
        c = countries[0]
        state["last_countries"] = [c]
        if metrics:
            state["last_metric"] = metrics[0]
        if target_year is not None:
            state["last_year"] = target_year
        state["last_intent"] = "country"
        if meta_asked and not metrics:
            return _country_summary(c, target_year, None, context), state
        return _country_summary(c, target_year, metrics[0] if metrics else None, context), state

    # Follow-up on previously mentioned country (supports pronouns and terse follow-ups like "2010?" or "Inflation?")
    ranking_words = ("highest", "lowest", "top", "bottom", "richest", "poorest", "fastest", "slowest", "largest", "smallest", "total", "average", "mean", "median", "summary", "summarize")
    terse_country_followup = (
        state["last_intent"] in ("country", "compare")
        and (metrics or target_year is not None or meta_asked)
        and not any(w in ql for w in ranking_words)
    )
    if (has_pronoun or (is_followup and state["last_intent"] in ("country", "compare")) or terse_country_followup) and state["last_countries"] and not cat_filter and not group_by_col:
        if not any(w in ql for w in ("highest", "lowest", "top", "bottom", "richest", "poorest", "fastest", "slowest", "largest", "smallest")):
            c = state["last_countries"][0]
            use_metric = metrics[0] if metrics else (None if meta_asked else state["last_metric"])
            use_year = target_year if target_year is not None else (state["last_year"] if (metrics and target_year is None and "latest" not in ql) else None)
            if metrics:
                state["last_metric"] = metrics[0]
            if target_year is not None:
                state["last_year"] = target_year
            return _country_summary(c, use_year, use_metric, context), state

    # 11. Rankings (highest / lowest / top N / bottom N / richest / poorest / fastest / count by category)
    is_lowest = any(w in ql for w in ("lowest", "smallest", "poorest", "slowest", "bottom", "least", "minimum", "min"))
    is_highest = any(w in ql for w in ("highest", "largest", "biggest", "richest", "fastest", "top", "most", "maximum", "max"))

    if is_lowest or is_highest or (is_followup and state["last_intent"] == "ranking" and (metrics or cat_filter or group_by_col or explicit_n)):
        ascending = True if is_lowest else (False if is_highest else (state["last_order"] == "lowest"))
        if not explicit_n:
            if is_followup and state["last_intent"] == "ranking":
                n_val = state["last_n"]
            elif not any(w in ql for w in ("top", "bottom", "countries")):
                n_val = 1

        if re.search(r"\b(most|fewest|how many)\s+countries\b", ql) and group_by_col:
            counts = context["snap"].groupby(group_by_col)[cols["id"]].nunique().sort_values(ascending=is_lowest)
            rows = "\n".join(f"{i}. **{idx}** — {int(cnt)} countries" for i, (idx, cnt) in enumerate(counts.head(n_val).items(), 1))
            return f"**Countries by {group_by_col} ({int(context['snap'][cols['date']].max())}):**\n{rows}" + _filter_note(fdf, df, cols), state

        use_metric = metrics[0] if metrics else (state["last_metric"] or ("GDP per Capita" if any(w in ql for w in ("richest", "poorest")) else "Population"))
        use_cat = cat_filter or (state["last_category"] if is_followup and state["last_intent"] == "ranking" and not cat_filter else None)
        state.update({
            "last_metric": use_metric,
            "last_category": use_cat,
            "last_order": "lowest" if ascending else "highest",
            "last_n": n_val,
            "last_intent": "ranking",
        })
        return _answer_ranking(use_metric, ascending, n_val, target_year, use_cat, group_by_col, context), state

    # 12. Category / region summary or grouped breakdown
    if cat_filter:
        state["last_category"] = cat_filter
        if metrics:
            state["last_metric"] = metrics[0]
        state["last_intent"] = "category"
        return _answer_category_summary(cat_filter, target_year, metrics[0] if metrics else None, context), state

    if group_by_col:
        use_metric = metrics[0] if metrics else "Population"
        state["last_metric"] = use_metric
        state["last_intent"] = "ranking"
        return _answer_ranking(use_metric, False, 10, target_year, None, group_by_col, context), state

    # 13. General KPI / Summary / Metric aggregate
    if any(w in ql for w in ("summary", "summarize", "overview", "key numbers", "kpi", "total", "average", "mean", "median", "how many countries", "how many rows", "how many records")):
        if metrics and any(w in ql for w in ("total", "average", "mean", "median")):
            m = metrics[0]
            yr_df = fdf[fdf[cols["date"]] == target_year] if target_year else context["snap"]
            yr = int(yr_df[cols["date"]].max()) if not yr_df.empty else None
            s = yr_df[m].dropna() if not yr_df.empty else pd.Series(dtype=float)
            if s.empty:
                return f"No non-missing **{m}** values in the current view.", state
            state["last_metric"] = m
            parts = [f"Mean: **{_fmt_val(m, s.mean())}**", f"Median: **{_fmt_val(m, s.median())}**"]
            if m in ("Population", "GDP", "Pop Change"):
                parts.insert(0, f"Total: **{_fmt_val(m, s.sum())}**")
            return f"**{m} ({yr}, {len(s):,} countries):** " + " | ".join(parts) + _filter_note(fdf, df, cols), state
        state["last_intent"] = "summary"
        return _answer_kpi_summary(context), state

    # 14. Clear honest fallback (never fabricate)
    return (
        "I could not match that to an available calculation in this dashboard, and I will not guess or invent figures.\n\n"
        "Try asking about:\n"
        "- A specific country or comparison (e.g. *\"Pakistan population in 2020\"* or *\"Compare India and China\"*)\n"
        "- Rankings (e.g. *\"Top 5 countries by GDP per capita\"* or *\"Highest inflation in South America\"*)\n"
        "- Summary, correlations, charts, or active filters (e.g. *\"Summarize the current view\"* or *\"Correlation between GDP per capita and pop growth\"*)"
    ), state
