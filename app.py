"""
app.py - World Population & Economy Dashboard (Streamlit).
Run with:  streamlit run app.py
"""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import assistant
import charts
import filters as flt

st.set_page_config(page_title="World Population Dashboard", page_icon="🌍", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {
    background: #F0F7F6;
    border: 1px solid #DCECE9;
    border-left: 4px solid #0F766E;
    padding: 12px 14px;
    border-radius: 8px;
    height: 100%;
    min-height: 108px;
}
div[data-testid="stMetricLabel"] {font-size: 0.85rem; color: #4B5563;}
div[data-testid="stMetricValue"] {font-size: 1.45rem; font-weight: 600; color: #111827;}
div[data-testid="stMetricDelta"] {font-size: 0.85rem;}
h2, h3 {color: #0F766E;}
h2 {margin-top: 0.75rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading and cleaning data...")
def get_data():
    return flt.load_data()


df = get_data()
cols = flt.detect_columns(df)
cmap = charts.build_color_maps(df, cols["categorical"])
DATE, IDC, NUM, CAT = cols["date"], cols["id"], cols["numeric"], cols["categorical"]
ADDITIVE = [c for c in ("Population", "GDP") if c in NUM] or NUM


def pick(label, options, default=None, key=None):
    idx = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=idx, key=key)


# =================== SIDEBAR : FILTERS ===================
dmin, dmax = int(df[DATE].min()), int(df[DATE].max())
DEFAULT_CAT = "Continent" if "Continent" in CAT else CAT[0]
DEFAULT_NUM = "GDP per Capita" if "GDP per Capita" in NUM else NUM[0]


def reset_filters():
    """One button puts every filter back to its default."""
    st.session_state["f_year"] = (dmin, dmax)
    st.session_state["f_search"] = ""
    st.session_state["f_multi"] = []
    for c in CAT:
        st.session_state[f"f_cat_{c}"] = []
    for c in NUM:
        lo, hi = float(df[c].min()), float(df[c].max())
        st.session_state[f"f_num_{c}"] = (lo, hi)


st.sidebar.title("Filters")
st.sidebar.button("↺ Reset all filters", on_click=reset_filters, width="stretch", type="primary")

date_range = st.sidebar.slider(f"{DATE} range", dmin, dmax, (dmin, dmax), key="f_year")

cat_col = st.sidebar.selectbox("Category filter - column", CAT, index=CAT.index(DEFAULT_CAT))
cat_values = st.sidebar.multiselect(f"Select {cat_col}", sorted(df[cat_col].dropna().unique()),
                                    key=f"f_cat_{cat_col}", placeholder="All")

multi_values = st.sidebar.multiselect(f"Multi-select {IDC}s", sorted(df[IDC].unique()),
                                      key="f_multi", placeholder="All")

num_col = st.sidebar.selectbox("Numeric filter - column", NUM, index=NUM.index(DEFAULT_NUM))
lo, hi = float(df[num_col].min()), float(df[num_col].max())
num_range = st.sidebar.slider(f"{num_col} range", lo, hi, (lo, hi), key=f"f_num_{num_col}")

search = st.sidebar.text_input("Search (country, capital, language...)", key="f_search",
                               placeholder="e.g. Pakistan, Islamabad, ur")

fdf = flt.apply_filters(df, cols, date_range=date_range, cat_col=cat_col, cat_values=cat_values,
                        multi_values=multi_values, num_col=num_col, num_range=num_range, search=search)

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(fdf):,}** of **{len(df):,}** rows")
st.sidebar.download_button("⬇ Download filtered data (CSV)", fdf.to_csv(index=False).encode(),
                           "filtered_data.csv", "text/csv", width="stretch")

# =================== HEADER ===================
st.title("World Population & Economy Dashboard")
st.markdown(
    "Explore how the world's population, wealth and inflation changed from **1960 to 2025** across "
    "**~215 countries**. Use the filters on the left - **every chart and number updates together**. "
    "*Data: World Bank, merged and cleaned with Pandas.*")

if fdf.empty:
    st.warning("No rows match the current filters. Click **Reset all filters** in the sidebar.")
    st.stop()

snap = flt.snapshot(fdf, cols)
latest = int(snap[DATE].max())

# =================== KPI CARDS ===================
st.subheader("Key numbers")
k = st.columns(4)
k[0].metric("Total records", f"{len(fdf):,}")
k[1].metric("Countries", f"{fdf[IDC].nunique():,}")
k[2].metric(f"Total population ({latest})", flt.human(snap["Population"].sum()))
avg_growth = fdf["Pop Growth %"].mean() if "Pop Growth %" in fdf else float("nan")
k[3].metric("Avg population growth", f"{avg_growth:.2f}% / yr" if math.isfinite(avg_growth) else "n/a")

k = st.columns(4)
g = snap.dropna(subset=["GDP per Capita"])
k[0].metric(f"Avg GDP per capita ({latest})", f"${g['GDP per Capita'].mean():,.0f}" if len(g) else "n/a")
if len(g):
    hi_r, lo_r = g.loc[g["GDP per Capita"].idxmax()], g.loc[g["GDP per Capita"].idxmin()]
    k[1].metric("Highest GDP per capita", hi_r[IDC], f"${hi_r['GDP per Capita']:,.0f}", delta_color="off")
    k[2].metric("Lowest GDP per capita", lo_r[IDC], f"${lo_r['GDP per Capita']:,.0f}", delta_color="off")
else:
    k[1].metric("Highest GDP per capita", "n/a")
    k[2].metric("Lowest GDP per capita", "n/a")
gr = snap.dropna(subset=["Pop Growth %"])
if len(gr):
    fast = gr.loc[gr["Pop Growth %"].idxmax()]
    k[3].metric("Fastest growing", fast[IDC], f"{fast['Pop Growth %']:.2f}%", delta_color="off")
else:
    k[3].metric("Fastest growing", "n/a")

st.caption(f"Snapshot charts (pie, histogram, bar, scatter, count, bubble) use the latest year in your selection: **{latest}**.")

# =================== SECTION 1 : COMPOSITION ===================
st.header("1. Composition")
c1, c2 = st.columns(2, gap="medium")
with c1:
    a, b = st.columns(2)
    pie_cat = a.selectbox("Pie: group by", CAT, index=CAT.index(DEFAULT_CAT), key="pie_c")
    pie_val = b.selectbox("Pie: measure", ADDITIVE, key="pie_v")
    st.pyplot(charts.pie_chart(fdf, cols, cmap, pie_cat, pie_val), clear_figure=True)
with c2:
    a, b = st.columns(2)
    cnt_cat = a.selectbox("Count plot: column", CAT, index=CAT.index("Subregion") if "Subregion" in CAT else 0, key="cnt_c")
    cnt_hue = b.selectbox("Split by (optional)", ["None"] + CAT, key="cnt_h")
    st.pyplot(charts.count_plot(fdf, cols, cmap, cnt_cat, None if cnt_hue == "None" else cnt_hue), clear_figure=True)

st.header("2. Trends over time")
c1, c2 = st.columns(2, gap="medium")
with c1:
    a, b = st.columns(2)
    ln_m = a.selectbox("Line: measure", NUM, key="ln_m")
    ln_n = b.slider("Top N countries", 3, 10, 5, key="ln_n")
    st.pyplot(charts.line_chart(fdf, cols, cmap, ln_m, ln_n), clear_figure=True)
with c2:
    a, b = st.columns(2)
    ar_m = a.selectbox("Area: measure", ADDITIVE, key="ar_m")
    ar_c = b.selectbox("Stack by", CAT, index=CAT.index(DEFAULT_CAT), key="ar_c")
    st.pyplot(charts.area_chart(fdf, cols, cmap, ar_m, ar_c), clear_figure=True)

st.header("3. Comparisons & distributions")
c1, c2 = st.columns(2, gap="medium")
with c1:
    a, b, c = st.columns(3)
    br_m = a.selectbox("Bar: measure", NUM, key="br_m")
    br_n = b.slider("How many", 5, 20, 10, key="br_n")
    br_o = c.radio("Order", ["Highest", "Lowest"], key="br_o", horizontal=True)
    st.pyplot(charts.bar_chart(fdf, cols, br_m, br_n, br_o == "Lowest"), clear_figure=True)
with c2:
    a, b, c = st.columns(3)
    hs_m = a.selectbox("Histogram: column", NUM, index=NUM.index(DEFAULT_NUM), key="hs_m")
    hs_b = b.slider("Bins", 10, 60, 30, key="hs_b")
    hs_l = c.checkbox("Log scale", value=True, key="hs_l")
    st.pyplot(charts.histogram(fdf, cols, hs_m, hs_b, hs_l), clear_figure=True)

c1, c2 = st.columns(2, gap="medium")
with c1:
    a, b = st.columns(2)
    bx_m = a.selectbox("Box plot: measure", NUM, index=NUM.index("Inflation") if "Inflation" in NUM else 0, key="bx_m")
    bx_c = b.selectbox("Box plot: group by", CAT, index=CAT.index(DEFAULT_CAT), key="bx_c")
    st.pyplot(charts.box_plot(fdf, cols, cmap, bx_m, bx_c), clear_figure=True)
    st.caption("Y-axis is limited to the 1st-99th percentile so extreme outliers do not squash the boxes.")
with c2:
    a, b = st.columns(2)
    vi_m = a.selectbox("Violin: measure", NUM, index=NUM.index("Pop Growth %") if "Pop Growth %" in NUM else 0, key="vi_m")
    vi_c = b.selectbox("Violin: group by", CAT, index=CAT.index(DEFAULT_CAT), key="vi_c")
    st.pyplot(charts.violin(fdf, cols, cmap, vi_m, vi_c), clear_figure=True)

st.header("4. Relationships")
c1, c2 = st.columns(2, gap="medium")
with c1:
    a, b, c = st.columns(3)
    sc_x = a.selectbox("Scatter: X", NUM, index=NUM.index(DEFAULT_NUM), key="sc_x")
    sc_y = b.selectbox("Scatter: Y", NUM, index=NUM.index("Pop Growth %") if "Pop Growth %" in NUM else min(1, len(NUM) - 1), key="sc_y")
    sc_h = c.selectbox("Colour by", CAT, index=CAT.index(DEFAULT_CAT), key="sc_h")
    sc_lx = st.checkbox("Log X axis", value=True, key="sc_lx")
    st.pyplot(charts.scatter(fdf, cols, cmap, sc_x, sc_y, sc_h, logx=sc_lx), clear_figure=True)
with c2:
    hm = st.radio("Heatmap: correlation method", ["spearman", "pearson"], horizontal=True, key="hm_m")
    st.pyplot(charts.heatmap(fdf, cols, hm), clear_figure=True)

st.header("5. Bonus charts")
with st.expander("Bubble chart", expanded=True):
    a, b, c, d = st.columns(4)
    bb_x = a.selectbox("X (log)", NUM, index=NUM.index(DEFAULT_NUM), key="bb_x")
    bb_y = b.selectbox("Y", NUM, index=NUM.index("Pop Growth %") if "Pop Growth %" in NUM else min(1, len(NUM) - 1), key="bb_y")
    bb_s = c.selectbox("Bubble size", ADDITIVE, key="bb_s")
    bb_h = d.selectbox("Colour", CAT, index=CAT.index(DEFAULT_CAT), key="bb_h")
    st.pyplot(charts.bubble(fdf, cols, cmap, bb_x, bb_y, bb_s, bb_h), clear_figure=True)
with st.expander("Pair plot (slower)"):
    feats = st.multiselect("Features", NUM, default=[c for c in ("Population", "GDP per Capita", "Pop Growth %") if c in NUM][:3], key="pp_f")
    pp_h = st.selectbox("Colour", CAT, index=CAT.index(DEFAULT_CAT), key="pp_h")
    if len(feats) >= 2 and st.button("Draw pair plot"):
        st.pyplot(charts.pair_plot(fdf, cols, cmap, pp_h, feats), clear_figure=True)

with st.expander("📄 View filtered data table"):
    st.dataframe(fdf, width="stretch", hide_index=True)

# =================== SECTION 6 : DASHBOARD ASSISTANT ===================
st.header("6. Dashboard Assistant")
st.caption(
    f"Ask questions about the current filtered data ({len(fdf):,} rows, "
    f"{fdf[IDC].nunique():,} countries, {int(fdf[DATE].min())}-{latest}), "
    "charts, statistics, or report insights."
)

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "assistant_state" not in st.session_state:
    st.session_state["assistant_state"] = assistant.default_state()

assistant_context = {
    "df": df,
    "fdf": fdf,
    "snap": snap,
    "cols": cols,
    "filters_state": {
        "date_range": date_range,
        "cat_col": cat_col,
        "cat_values": cat_values,
        "multi_values": multi_values,
        "num_col": num_col,
        "num_range": num_range,
        "search": search,
    },
    "chart_state": {
        "pie_cat": pie_cat, "pie_val": pie_val,
        "cnt_cat": cnt_cat, "cnt_hue": cnt_hue,
        "ln_m": ln_m, "ln_n": ln_n,
        "ar_m": ar_m, "ar_c": ar_c,
        "br_m": br_m, "br_n": br_n, "br_o": br_o,
        "hs_m": hs_m, "hs_b": hs_b, "hs_l": hs_l,
        "bx_m": bx_m, "bx_c": bx_c,
        "vi_m": vi_m, "vi_c": vi_c,
        "sc_x": sc_x, "sc_y": sc_y, "sc_h": sc_h, "sc_lx": sc_lx,
        "hm": hm,
        "bb_x": bb_x, "bb_y": bb_y, "bb_s": bb_s, "bb_h": bb_h,
    },
}

pending_prompt = None
if not st.session_state["chat_messages"]:
    q_cols = st.columns(3)
    starters = [
        "Summarize the current view",
        "Top 5 countries by GDP per Capita",
        "What are the key findings?",
    ]
    for idx, label in enumerate(starters):
        if q_cols[idx].button(label, key=f"starter_{idx}", width="stretch"):
            pending_prompt = label

chat_box = st.container(height=340, border=True)
with chat_box:
    if not st.session_state["chat_messages"]:
        with st.chat_message("assistant"):
            st.markdown(
                "Ask a question about countries, indicators (`Population`, `GDP`, `GDP per Capita`, "
                "`Pop Growth %`, `Inflation`), correlations, charts, or active filters."
            )
    else:
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

with st.form("dashboard_assistant_form", clear_on_submit=True):
    in_col, btn_col, clr_col = st.columns([8, 1.2, 1.2])
    user_q = in_col.text_input(
        "Ask a question",
        placeholder="e.g. Tell me about Pakistan, Compare India and China, What filters are active?",
        label_visibility="collapsed",
        key="assistant_input",
    )
    submitted = btn_col.form_submit_button("Ask", type="primary", width="stretch")
    cleared = clr_col.form_submit_button("Clear", width="stretch")

if cleared:
    st.session_state["chat_messages"] = []
    st.session_state["assistant_state"] = assistant.default_state()
    st.rerun()

active_query = pending_prompt or (user_q.strip() if submitted and user_q.strip() else None)
if active_query:
    reply, new_state = assistant.answer_question(
        active_query, assistant_context, st.session_state["assistant_state"]
    )
    st.session_state["assistant_state"] = new_state
    st.session_state["chat_messages"].append({"role": "user", "content": active_query})
    st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
    st.rerun()

plt.close("all")
st.caption("Built for the Exploratory Data Analysis course - Data: World Bank (via datasets.io) & UN country codes.")
