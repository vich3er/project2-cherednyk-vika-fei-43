import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import datetime as dt  # noqa: E402

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from streamlit_app import api_client, ui  # noqa: E402

st.set_page_config(page_title="Compare", page_icon="⚖️", layout="wide")
st.title("⚖️ Model comparison")
ui.connect()
info = ui.data_info()
models = api_client.list_models()
if not models:
    st.info("No trained model yet. Go to the **Train** page, train at least one model, then come back.")
    st.stop()

# ---------------------------------------------------------------- table + bar chart
rows = []
for m in models:
    row = {"Model": m["name"], "Type": m["label"], "Features": len(m["features"]), "Train time (s)": m["train_seconds"]}
    for split in ("validation", "test"):
        for k, label in ui.METRIC_LABELS.items():
            row[f"{split} {label}"] = m["metrics"]["model"][split][k]
    rows.append(row)
base = models[0]["metrics"]["baseline"]
brow = {"Model": "baseline", "Type": "Store × weekday mean", "Features": None, "Train time (s)": None}
for split in ("validation", "test"):
    for k, label in ui.METRIC_LABELS.items():
        brow[f"{split} {label}"] = base[split][k]
table = pd.DataFrame(rows + [brow])

st.subheader("Metrics (open days)")
fmt = {c: "{:.4f}" for c in table.columns if "logSales" in c}
fmt.update({c: "{:,.0f}" for c in table.columns if c.endswith(("MAE", " RMSE"))})
fmt.update({c: "{:.1%}" for c in table.columns if c.endswith("WAPE")})
fmt.update({c: "{:.3f}" for c in table.columns if c.endswith("R²")})
st.dataframe(table.style.format(fmt, na_rep="–"), width="stretch", hide_index=True)

metric = st.selectbox("Metric for the bar chart", list(ui.METRIC_LABELS.values()), index=3)
long = table.melt(id_vars="Model", value_vars=[f"{s} {metric}" for s in ("validation", "test")], var_name="split", value_name=metric)
long["split"] = long["split"].str.split().str[0]
st.plotly_chart(px.bar(long, x="Model", y=metric, color="split", barmode="group", title=f"{metric}: validation vs test"),
                width="stretch")
st.caption("Lower is better for all metrics except R². The baseline is the store's mean training sales for that weekday.")

# ---------------------------------------------------------------- overlaid time series
st.subheader("Actual vs predicted over time")
c1, c2, c3 = st.columns([1, 2, 2])
store = c1.selectbox("Store", info["stores"])
chosen = c2.multiselect("Models", [m["name"] for m in models], default=[m["name"] for m in models])
t_start = dt.date.fromisoformat(info["periods"]["test"][0])
t_end = dt.date.fromisoformat(info["periods"]["test"][1])
v_start = dt.date.fromisoformat(info["periods"]["validation"][0])
rng = c3.date_input("Date range (2015)", (t_start, t_end), min_value=v_start, max_value=t_end)
if len(rng) != 2 or not chosen:
    st.info("Select a full date range and at least one model.")
    st.stop()

fig = go.Figure()
try:
    with st.spinner("Requesting forecasts…"):
        for i, name in enumerate(chosen):
            res = api_client.forecast(name, [store], str(rng[0]), str(rng[1]))
            df = pd.DataFrame(res["forecasts"])
            if i == 0:
                fig.add_trace(go.Scatter(x=df["date"], y=df["actual_sales"], name="actual", line=dict(color="black", width=2)))
            fig.add_trace(go.Scatter(x=df["date"], y=df["predicted_sales"], name=name, line=dict(dash="dot")))
except api_client.ApiError as e:
    ui.show_api_error(e)
    st.stop()
fig.update_layout(title=f"Store {store}: daily sales", xaxis_title="Date", yaxis_title="Sales")
st.plotly_chart(fig, width="stretch")
