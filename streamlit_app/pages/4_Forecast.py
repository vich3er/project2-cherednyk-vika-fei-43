import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import datetime as dt  # noqa: E402

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from streamlit_app import api_client, ui  # noqa: E402

st.set_page_config(page_title="Forecast", page_icon="🔮", layout="wide")
st.title("🔮 Forecasting")
ui.connect()
info = ui.data_info()
models = [m["name"] for m in api_client.list_models()]
if not models:
    st.info("No trained model yet, so there is nothing to forecast with. "
            "Go to the **Train** page, train a model, then come back here.")
    st.stop()

d0 = dt.date.fromisoformat(info["periods"]["validation"][0])
d1 = dt.date.fromisoformat(info["periods"]["test"][1])
tab_hold, tab_scen = st.tabs(["Holdout forecast (2015)", "Scenario forecast (what-if)"])

# ================================================================ holdout
with tab_hold:
    c1, c2, c3 = st.columns([1, 2, 2])
    model = c1.selectbox("Model", models, key="h_model")
    stores = c2.multiselect("Stores", info["stores"], default=info["stores"][:2], key="h_stores")
    rng = c3.date_input("Date range", (dt.date.fromisoformat(info["periods"]["test"][0]), d1), min_value=d0, max_value=d1, key="h_rng")
    if st.button("Run holdout forecast", type="primary", key="h_run"):
        if not stores or len(rng) != 2:
            st.warning("Select at least one store and a full date range.")
        else:
            try:
                with st.spinner("Forecasting…"):
                    st.session_state["holdout"] = api_client.forecast(model, stores, str(rng[0]), str(rng[1]))
            except api_client.ApiError as e:
                ui.show_api_error(e)
    res = st.session_state.get("holdout")
    if res:
        df = pd.DataFrame(res["forecasts"])
        view = st.radio("View", ["Per store", "Total of selected stores"], horizontal=True)
        fig = go.Figure()
        if view == "Per store":
            for s, g in df.groupby("store"):
                fig.add_trace(go.Scatter(x=g["date"], y=g["actual_sales"], name=f"Store {s} actual"))
                fig.add_trace(go.Scatter(x=g["date"], y=g["predicted_sales"], name=f"Store {s} forecast", line=dict(dash="dot")))
        else:
            tot = df.groupby("date")[["actual_sales", "predicted_sales"]].sum().reset_index()
            fig.add_trace(go.Scatter(x=tot["date"], y=tot["actual_sales"], name="actual (total)", line=dict(color="black")))
            fig.add_trace(go.Scatter(x=tot["date"], y=tot["predicted_sales"], name="forecast (total)", line=dict(dash="dot")))
        fig.update_layout(title=f"Daily sales – model '{res['model']}'", xaxis_title="Date", yaxis_title="Sales")
        st.plotly_chart(fig, width="stretch")
        if res.get("metrics_by_store"):
            mt = pd.DataFrame(res["metrics_by_store"]).T.rename(columns=ui.METRIC_LABELS)
            mt.index.name = "Store"
            tot = pd.DataFrame({"Total (daily sums)": res["metrics_total"]}).T.rename(columns=ui.METRIC_LABELS)
            st.write("**Metrics per store and for the aggregated total** (open days)")
            st.dataframe(ui.format_metrics(pd.concat([mt, tot]).rename(columns={"n_rows": "Rows"})), width="stretch")
            if res.get("note"):
                st.caption(res["note"])
        st.download_button("Download forecast as CSV", df.to_csv(index=False).encode(), "forecast.csv", "text/csv")

# ================================================================ scenario
with tab_scen:
    st.write("Set calendar values for a store and a future period. Store attributes come from the stored data; "
             f"calendar features come from the dates. (The data ends {info['periods']['test'][1]}.)")
    c1, c2, c3 = st.columns([1, 1, 2])
    s_model = c1.selectbox("Model", models, key="s_model")
    s_store = c2.selectbox("Store", info["stores"], key="s_store")
    default_start = d1 + dt.timedelta(days=1)
    s_rng = c3.date_input("Future date range", (default_start, default_start + dt.timedelta(days=13)),
                          min_value=d0, key="s_rng")
    k1, k2, k3, k4 = st.columns(4)
    r_promo = k1.selectbox("Promo", [1, 0], key="s_promo")
    r_school = k2.selectbox("SchoolHoliday", [0, 1], key="s_school")
    r_state = k3.selectbox("StateHoliday", info["state_holiday_values"], key="s_state")
    r_open = k4.selectbox("Open", ["Auto (Sundays closed)", "Open", "Closed"], key="s_open")

    if len(s_rng) == 2:
        days = pd.date_range(s_rng[0], s_rng[1])
        table = pd.DataFrame({
            "Date": days.date, "Promo": bool(r_promo), "SchoolHoliday": bool(r_school), "StateHoliday": r_state,
            "Open": [(d.day_of_week != 6) if r_open.startswith("Auto") else r_open == "Open" for d in days]})
        st.write("**Per-day overrides** – edit any cell (the table resets when you change the values above)")
        edit_key = f"edit_{s_rng[0]}_{s_rng[1]}_{r_promo}_{r_school}_{r_state}_{r_open}"
        edited = st.data_editor(
            table, key=edit_key, hide_index=True, width="stretch", disabled=["Date"],
            column_config={"StateHoliday": st.column_config.SelectboxColumn(options=info["state_holiday_values"], required=True),
                           "Promo": st.column_config.CheckboxColumn(), "SchoolHoliday": st.column_config.CheckboxColumn(),
                           "Open": st.column_config.CheckboxColumn()})
        if st.button("Run scenario forecast", type="primary", key="s_run"):
            def scenario(promo_override=None):
                return {"overrides": [{"date": str(r.Date), "promo": int(r.Promo if promo_override is None else promo_override),
                                      "school_holiday": int(r.SchoolHoliday), "state_holiday": str(r.StateHoliday),
                                      "open": int(r.Open)} for r in edited.itertuples()]}
            try:
                with st.spinner("Forecasting 3 variants (as edited, Promo on, Promo off)…"):
                    args = (s_model, [s_store], str(s_rng[0]), str(s_rng[1]))
                    st.session_state["scenario"] = {
                        "base": api_client.forecast(*args, scenario()),
                        "on": api_client.forecast(*args, scenario(1)),
                        "off": api_client.forecast(*args, scenario(0))}
            except api_client.ApiError as e:
                ui.show_api_error(e)
    else:
        st.info("Select a full date range.")

    sc = st.session_state.get("scenario")
    if sc:
        base, on, off = (pd.DataFrame(sc[k]["forecasts"]) for k in ("base", "on", "off"))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=base["date"], y=base["predicted_sales"], name="Forecast (as edited)", line=dict(width=3, color="black")))
        fig.add_trace(go.Scatter(x=on["date"], y=on["predicted_sales"], name="Promo on every day", line=dict(dash="dot", color="green")))
        fig.add_trace(go.Scatter(x=off["date"], y=off["predicted_sales"], name="Promo off every day", line=dict(dash="dot", color="crimson")))
        if base["actual_sales"].notna().any():
            fig.add_trace(go.Scatter(x=base["date"], y=base["actual_sales"], name="actual (where known)", line=dict(color="grey")))
        fig.update_layout(title=f"Store {base['store'].iloc[0]} – scenario forecast ('{sc['base']['model']}')",
                          xaxis_title="Date", yaxis_title="Sales")
        st.plotly_chart(fig, width="stretch")
        t_on, t_off = on["predicted_sales"].sum(), off["predicted_sales"].sum()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total, as edited", f"{base['predicted_sales'].sum():,.0f}")
        m2.metric("Total, Promo on", f"{t_on:,.0f}")
        m3.metric("Total, Promo off", f"{t_off:,.0f}")
        m4.metric("Promo effect", f"{t_on - t_off:+,.0f}", f"{(t_on / t_off - 1):+.1%}" if t_off else None)
        st.caption("Promo effect = forecast with Promo = 1 on all days minus Promo = 0 on all days (closed days stay 0).")
        st.dataframe(base[["date", "open", "promo", "school_holiday", "state_holiday", "predicted_sales"]], width="stretch", hide_index=True)
        st.download_button("Download scenario forecast as CSV", base.to_csv(index=False).encode(), "scenario_forecast.csv", "text/csv")
