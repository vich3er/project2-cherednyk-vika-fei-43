import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from streamlit_app import api_client, ui  # noqa: E402

st.set_page_config(page_title="Train", page_icon="🏋️", layout="wide")
st.title("🏋️ Model training")
ui.connect()
info = ui.data_info()

# ---------------------------------------------------------------- form (nothing is trained until the button is pressed)
st.subheader("1. Configure")
c1, c2 = st.columns([1, 1])
model_type = c1.selectbox("Model type", list(info["model_types"]), format_func=info["model_types"].get)
name = c2.text_input("Save as (model name)", value=model_type, key=f"name_{model_type}",
                     help="Letters, digits, _ and - only. Re-using a name overwrites that model.")
existing = {m["name"] for m in api_client.list_models()}
if name in existing:
    c2.warning(f"A model called '{name}' exists and will be overwritten.")

f1, f2 = st.columns(2)
num = f1.multiselect("Numerical features", info["features"]["numerical"], default=info["features"]["numerical"])
cat = f2.multiselect("Categorical features", info["features"]["categorical"], default=info["features"]["categorical"])
features = num + cat
st.caption("`Customers` is not offered: it is only known after the day ends (target leakage).")

st.write("**Hyperparameters**")
params: dict = {}
specs = info["tunable_parameters"][model_type]
cols = st.columns(min(len(specs), 3))
for i, sp in enumerate(specs):
    col, key = cols[i % len(cols)], f"{model_type}_{sp['name']}"
    if sp["type"] == "int":
        params[sp["name"]] = col.number_input(sp["label"], int(sp["min"]), int(sp["max"]), int(sp["default"]), step=1, key=key, help=sp["help"] or None)
    elif sp["type"] == "float":
        params[sp["name"]] = col.number_input(sp["label"], float(sp["min"]), float(sp["max"]), float(sp["default"]),
                                              step=0.01 if float(sp["default"]) >= 0.01 else float(sp["default"]) / 2, format="%.5f", key=key, help=sp["help"] or None)
    else:  # int_list, entered as comma-separated text
        text = col.text_input(sp["label"], ",".join(map(str, sp["default"])), key=key, help=sp["help"] or None)
        params[sp["name"]] = text

train_clicked = st.button("Train Model", type="primary", disabled=not features)
if not features:
    st.warning("Select at least one feature.")

if train_clicked:
    try:
        with st.spinner(f"Training {info['model_types'][model_type]} … this can take about a minute."):
            meta = api_client.train(model_type, name or None, features, params)
        st.session_state["selected_model"] = meta["name"]
        st.success(f"Trained '{meta['name']}' in {meta['train_seconds']:.1f} s.")
    except api_client.ApiError as e:
        ui.show_api_error(e)

# ---------------------------------------------------------------- results (read from the service, never retrains)
st.divider()
st.subheader("2. Results")
models = api_client.list_models()
if not models:
    st.info("No trained model yet – configure a model above and press **Train Model**.")
    st.stop()
names = [m["name"] for m in models]
default = names.index(st.session_state["selected_model"]) if st.session_state.get("selected_model") in names else len(names) - 1
chosen = st.selectbox("Show results for", names, index=default)
st.session_state["selected_model"] = chosen
meta = api_client.get_model(chosen)

t1, t2, t3 = st.columns(3)
t1.metric("Model", meta["label"])
t2.metric("Training time", f"{meta['train_seconds']:.1f} s")
t3.metric("Features", len(meta["features"]))
st.caption(f"Features: {', '.join(meta['features'])}  ·  Params: {meta['params']}")

st.write("**Metrics on open days** (RMSE (logSales) is the notebook's metric; the others are on the Sales scale)")
st.dataframe(ui.format_metrics(ui.metrics_frame(meta)), width="stretch", hide_index=True)
st.caption("Baseline = the store's mean training-period sales for that weekday. "
           "Validation was used for early stopping / learning curves; test only for the final numbers.")

ev = api_client.get_evaluation(chosen)
split = st.radio("Evaluation split for the plots", ["test", "validation"], horizontal=True)
d = pd.DataFrame(ev[split])
d["residual"] = d["actual"] - d["predicted"]
p1, p2 = st.columns(2)
sample = d.sample(min(4000, len(d)), random_state=0)
fig = px.scatter(sample, x="actual", y="predicted", opacity=0.4, title=f"Actual vs predicted Sales ({split})")
lim = [0, float(max(d["actual"].max(), d["predicted"].max()))]
fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="perfect", line=dict(dash="dash", color="grey")))
p1.plotly_chart(fig, width="stretch")
p2.plotly_chart(px.histogram(d, x="residual", nbins=60, title=f"Residuals: actual − predicted ({split})"), width="stretch")

q1, q2 = st.columns(2)
if meta.get("feature_importance"):
    imp = pd.DataFrame({"feature": list(meta["feature_importance"]), "importance": list(meta["feature_importance"].values())}).sort_values("importance")
    q1.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                           title="Feature importance (one-hot columns summed per feature)"), width="stretch")
else:
    q1.info("Feature importance is not available for this model type.")
lc = meta.get("learning_curve")
if lc:
    curve = pd.DataFrame({"iteration": range(1, len(lc["train"]) + 1), "train": lc["train"], "validation": lc["validation"]})
    fig = px.line(curve.melt("iteration", var_name="set", value_name=lc["metric"]), x="iteration", y=lc["metric"], color="set",
                  title="Learning curve")
    if lc.get("best_iteration"):
        fig.add_vline(x=lc["best_iteration"], line_dash="dash", annotation_text="best iteration")
    q2.plotly_chart(fig, width="stretch")
else:
    q2.info("No learning curve for this model type.")
