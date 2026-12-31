# 🌍 World Population & Economy Dashboard

An interactive Streamlit dashboard that explores how the population, wealth (GDP) and inflation of ~215
countries changed between **1960 and 2025**. Built for the *Exploratory Data Analysis* course project.

**Main question:** *Do richer countries really grow more slowly, and which continents drive world population growth?*

## Dataset (source & license)
All four files are in `data/` with their **original names** as downloaded:

| File | What it holds | Source | License |
|---|---|---|---|
| `population.csv` | Population per country per year | World Bank (SP.POP.TOTL) via https://github.com/datasets/population | ODC-PDDL-1.0 |
| `gdp.csv` | GDP in current US$ | World Bank (NY.GDP.MKTP.CD) via https://github.com/datasets/gdp | CC-BY-4.0 |
| `inflation-consumer.csv` | Consumer-price inflation % | World Bank (FP.CPI.TOTL.ZG) via https://github.com/datasets/inflation | CC-BY-4.0 (data) / PDDL-1.0 (packaging) |
| `country-codes.csv` | Continent, region, capital, language... | https://github.com/datasets/country-codes | ODC-PDDL-1.0 (underlying ISO code rights are noted by the maintainers as unclear; fine for coursework) |

After merging: **14,160 rows x 20 columns** (7 numeric, 7 categorical, 5 text, 1 year column).

## Data cleaning (Pandas) - see `filters.py` and `notebooks/analysis.ipynb`
* Removed World Bank **aggregates** ("World", "High income", ...) that are not countries (265 -> 215 entities)
* Fixed the continent code `NA` (North America) being read as *missing* by Pandas
* Merged 4 files on country code + year; dropped duplicates; stripped whitespace
* Handled missing values: short GDP gaps interpolated (max 2 yrs, inside a series only); other gaps left as `NaN`
* Created features: GDP per capita, population growth %, yearly population change, GDP growth %,
  income group (by latest GDP per capita), size class
* Outliers (hyperinflation) are real, so kept; plots only limit the axis

## Install and run
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501. The EDA notebook: `jupyter notebook notebooks/analysis.ipynb`.

## Features
* **Charts (10 required + 2 bonus):** pie, histogram, line, bar, scatter, box, correlation heatmap, area, count plot, violin; bubble and pair plot
* **Filters (all linked to every chart):** year range, category dropdown (any categorical column), numeric range slider (any numeric column), multi-select countries, text search, one-click reset
* **KPI cards:** records, countries, total population, average growth, highest / lowest GDP per capita, fastest growing country
* Each chart lets you switch the column(s) it uses; CSV download of the filtered data
* **Dataset-agnostic:** `filters.detect_columns()` finds date / numeric / categorical columns automatically

## Project structure
```
data/            original csv files
notebooks/       analysis.ipynb (EDA)
app.py           dashboard UI
charts.py        chart functions
filters.py       cleaning + filter functions
requirements.txt
```

## Main insights
1. World population grew from **3.0 billion (1960) to 8.2 billion (2025)**.
2. **Asia holds 58.6%** of people, Africa 18.9%, Europe only 9.1%. India (1.46B) and China (1.41B) are the two largest; Pakistan is 5th (255M).
3. **Africa grew 5.5x** since 1960, Asia 2.9x, Europe only 1.2x.
4. Since 2015, low-income countries grew **2.5% per year** vs **0.6%** for high-income and upper-middle ones.
5. GDP per capita and growth are negatively correlated (**Spearman -0.47**): richer countries grow more slowly.
6. Gulf states (UAE, Saudi Arabia, Oman) grow fastest recently, driven by migration.
7. Median inflation is highest and most volatile in **South America (8.5%)** vs 3.4% in Europe.

*Limitations:* GDP is in current (not inflation-adjusted) US$; income groups use fixed thresholds on the latest GDP per capita, not the official World Bank classification.
