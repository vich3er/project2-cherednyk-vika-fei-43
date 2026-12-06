import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from streamlit_app import eda_data  # noqa: E402

st.set_page_config(page_title="EDA", page_icon="🔎", layout="wide")
st.title("🔎 Data exploration")

try:
    df = eda_data.load_all()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------- filters (apply to every chart)
st.sidebar.header("Filters")
dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
all_stores = sorted(df["Store"].unique())
picked = st.sidebar.multiselect("Stores (empty = all)", all_stores)
open_only = st.sidebar.checkbox("Open days only", value=True, help="Closed days have Sales = 0 and would dominate the plots.")
if len(rng) != 2:
    st.info("Pick an end date to apply the date filter.")
    st.stop()
mask = (df["Date"].dt.date >= rng[0]) & (df["Date"].dt.date <= rng[1])
if picked:
    mask &= df["Store"].isin(picked)
f = df[mask]
fo = f[f["Open"] == 1] if open_only else f
if f.empty:
    st.warning("No rows match the current filters.")
    st.stop()
st.sidebar.caption(f"{len(f):,} rows · {f['Store'].nunique()} stores selected")

tabs = st.tabs(["Overview", "Distributions", "Time series", "Weekday & promo", "Categories", "Relationships"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Rows", f"{len(f):,}")
    c[1].metric("Columns", f.shape[1])
    c[2].metric("Stores", f["Store"].nunique())
    c[3].metric("Closed-day share", f"{(f['Open'] == 0).mean():.1%}")
    st.write(f"**Date range:** {f['Date'].min().date()} → {f['Date'].max().date()}")
    st.write("**Column types**")
    st.dataframe(f.dtypes.astype(str).rename("dtype").to_frame().T, width="stretch")
    st.write("**Sample rows**")
    st.dataframe(f.sample(min(10, len(f)), random_state=0).sort_values(["Store", "Date"]), width="stretch", hide_index=True)
    st.caption("`Customers` is only known after the day ends, so it is used here for exploration but never as a model feature.")

# ---------------------------------------------------------------- distributions
with tabs[1]:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(fo, x="Sales", nbins=60, title="Distribution of Sales"), width="stretch")
    c2.plotly_chart(px.histogram(fo, x="logSales", nbins=60, title="Distribution of logSales = log(1 + Sales)"), width="stretch")
    st.caption("Sales are right-skewed; the log transform makes them roughly symmetric, which is why the models predict logSales.")

# ---------------------------------------------------------------- time series
with tabs[2]:
    agg = st.radio("Aggregation", ["Daily", "Weekly", "Monthly"], horizontal=True)
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[agg]
    total = f.set_index("Date")["Sales"].resample(rule).sum().reset_index()
    st.plotly_chart(px.line(total, x="Date", y="Sales", title=f"Total sales ({agg.lower()}) – selected stores"), width="stretch")

    st.subheader("Daily sales of selected stores")
    candidates = picked or all_stores
    default = candidates[:3]
    series_stores = st.multiselect("Stores to plot", candidates, default=default, key="series_stores")
    if series_stores:
        s = f[f["Store"].isin(series_stores)].assign(Store=lambda d: d["Store"].astype(str))
        st.plotly_chart(px.line(s, x="Date", y="Sales", color="Store", title="Daily sales per store"), width="stretch")
    else:
        st.info("Select at least one store.")

    st.subheader("Top stores by total sales")
    n_sel = f["Store"].nunique()
    n = st.slider("Number of stores", 3, min(30, n_sel), min(10, n_sel)) if n_sel > 3 else n_sel
    top = f.groupby("Store")["Sales"].sum().nlargest(n).reset_index().assign(Store=lambda d: d["Store"].astype(str))
    st.plotly_chart(px.bar(top, x="Store", y="Sales", title=f"Top {n} stores by total sales"), width="stretch")

# ---------------------------------------------------------------- weekday & promo
with tabs[3]:
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    b = fo.assign(Promo=fo["Promo"].map({0: "No promo", 1: "Promo"}))
    st.plotly_chart(px.box(b, x="weekday", y="Sales", color="Promo", category_orders={"weekday": order},
                           title="Sales by weekday, split by Promo"), width="stretch")

# ---------------------------------------------------------------- categories
with tabs[4]:
    def bar(col, title, label=None):
        g = fo.groupby(col)["Sales"].mean().reset_index()
        g[col] = g[col].astype(str)
        return px.bar(g, x=col, y="Sales", title=title, labels={"Sales": "Mean sales per store-day"})
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar("StoreType", "Mean sales by StoreType"), width="stretch")
    c2.plotly_chart(bar("Assortment", "Mean sales by Assortment"), width="stretch")
    c3, c4 = st.columns(2)
    c3.plotly_chart(bar("StateHoliday", "Mean sales by StateHoliday (0 = none; a, b, c = holiday types)"), width="stretch")
    c4.plotly_chart(bar("SchoolHoliday", "Mean sales by SchoolHoliday"), width="stretch")
    st.plotly_chart(bar("month", "Mean sales by month"), width="stretch")
    if open_only:
        st.caption("Open days only. Holiday types b/c may have very few open days, so their means are noisy.")

# ---------------------------------------------------------------- relationships
with tabs[5]:
    c1, c2 = st.columns(2)
    sample = fo.sample(min(5000, len(fo)), random_state=0)
    c1.plotly_chart(px.scatter(sample, x="Customers", y="Sales", opacity=0.4,
                               title="Sales vs Customers (sample of 5,000 days)"), width="stretch")
    per_store = fo.groupby("Store").agg(Sales=("Sales", "mean"), CompetitionDistance=("CompetitionDistance", "first")).reset_index()
    c2.plotly_chart(px.scatter(per_store, x="CompetitionDistance", y="Sales", log_x=True, hover_name="Store",
                               title="Mean sales vs CompetitionDistance (one point per store)"), width="stretch")
    st.caption("Sales and Customers are almost proportional – exactly why Customers would be target leakage as a feature. "
               "CompetitionDistance shows a weak relation at store level.")
