"""Home page. Run from the project root:  streamlit run streamlit_app/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from streamlit_app import api_client, ui  # noqa: E402

st.set_page_config(page_title="Rossmann sales forecasting", page_icon="📈", layout="wide")
st.title("📈 Rossmann store sales forecasting")
st.write("A demo pipeline: this Streamlit app only talks to a separate **FastAPI ML service** over REST. "
         "Use the pages in the sidebar, in this order:")
st.markdown("""
1. **EDA** – explore the data (filters apply to every chart)
2. **Train** – pick a model, features and hyperparameters, then press *Train Model*
3. **Compare** – compare all trained models against a naive baseline
4. **Forecast** – holdout forecasts for 2015 and what-if scenarios for future dates
""")

health = ui.connect()
info = ui.data_info()
c1, c2, c3 = st.columns(3)
c1.metric("Stores", len(info["stores"]))
c2.metric("Training period", f"{info['periods']['train'][0]} → {info['periods']['train'][1]}")
c3.metric("2015 period (validation + test)", f"{info['periods']['validation'][0]} → {info['periods']['test'][1]}")

st.subheader("Trained models")
try:
    models = api_client.list_models()
except api_client.ApiError as e:
    ui.show_api_error(e)
    models = []
if models:
    st.dataframe([{"Name": m["name"], "Type": m["label"], "Features": len(m["features"]),
                   "Test WAPE": m["metrics"]["model"]["test"]["wape"], "Trained": m["created_at"]} for m in models],
                 width="stretch", hide_index=True)
else:
    st.info("No trained model yet. Open the **Train** page to train one.")

with st.expander("Modelling notes"):
    for n in info["notes"]:
        st.write("• " + n)
    st.write(f"Validation = 2015 before {info['periods']['test'][0]}, test = from {info['periods']['test'][0]}. "
             "Validation is used for early stopping and learning curves; test only for the final metrics.")
