"""Titanic risk dashboard.

Part A (EDA) and Part B (serving) meet here: charts come from the data,
insight captions come from reports/eda_findings.json exported by the Colab
notebook, and every live score is an HTTP call to the FastAPI container.
The dashboard never loads model.pkl itself.

Run:  streamlit run dashboard/dashboard.py
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
API_URL = os.getenv("API_URL", "http://localhost:8000")
FINDINGS = ROOT / "reports" / "eda_findings.json"

st.set_page_config(page_title="Titanic Risk", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "titanic.csv")


@st.cache_data
def load_findings():
    if FINDINGS.exists():
        return json.loads(FINDINGS.read_text())
    return {}


def api_get(path):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=5)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


df = load_data()
findings = load_findings()

st.title("Titanic survival risk")
st.caption("Scoring passengers so rescue capacity goes where it changes the outcome. "
           "A missed survivor costs a life; a wasted lifeboat slot costs a seat.")

health = api_get("/health")
if health and health.get("model_loaded"):
    st.success(f"Scoring API online at {API_URL}")
else:
    st.error(f"Scoring API unreachable at {API_URL}. Start it with `docker compose up`.")

# ---------------- Filters ----------------
c1, c2, c3 = st.columns(3)
pclass = c1.multiselect("Class", sorted(df["Pclass"].unique()),
                        default=sorted(df["Pclass"].unique()))
sex = c2.multiselect("Sex", df["Sex"].unique(), default=list(df["Sex"].unique()))
emb = c3.multiselect("Embarked", df["Embarked"].dropna().unique(),
                     default=list(df["Embarked"].dropna().unique()))

d = df[df["Pclass"].isin(pclass) & df["Sex"].isin(sex) & df["Embarked"].isin(emb)]

# ---------------- KPIs ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Passengers", len(d))
k2.metric("Survival rate", f"{d['Survived'].mean():.1%}" if len(d) else "-")
k3.metric("Median fare", f"£{d['Fare'].median():.2f}" if len(d) else "-")
k4.metric("Age missing", f"{d['Age'].isna().mean():.1%}" if len(d) else "-")

st.divider()

# ---------------- EDA charts ----------------
tabs = st.tabs(["Who survived", "Missingness", "Fare & age", "Live scoring", "Model card"])

with tabs[0]:
    st.subheader(findings.get("chart_1_title", "Sex is the strongest single split"))
    g = d.groupby(["Sex", "Pclass"])["Survived"].mean().reset_index()
    st.plotly_chart(px.bar(g, x="Pclass", y="Survived", color="Sex", barmode="group",
                           labels={"Survived": "Survival rate"}), use_container_width=True)
    st.info(findings.get("insight_1",
            "Class modulates the effect but does not reverse it: third-class women "
            "still out-survive first-class men."))

    st.subheader(findings.get("chart_2_title", "Family size has a non-linear effect"))
    fam = d.assign(family=d["SibSp"] + d["Parch"] + 1)
    g2 = fam.groupby("family")["Survived"].agg(["mean", "count"]).reset_index()
    st.plotly_chart(px.bar(g2, x="family", y="mean", hover_data=["count"],
                           labels={"mean": "Survival rate", "family": "Family size"}),
                    use_container_width=True)
    st.info(findings.get("insight_2",
            "Small families (2-4) fare best. Solo travellers and large families both "
            "do worse, which is why family size is bucketed rather than used raw."))

with tabs[1]:
    st.subheader(findings.get("chart_3_title",
                              "Missing cabin is itself a signal, not just a gap"))
    miss = (d.isna().mean().sort_values(ascending=False) * 100).reset_index()
    miss.columns = ["column", "percent_missing"]
    st.plotly_chart(px.bar(miss[miss["percent_missing"] > 0], x="column",
                           y="percent_missing"), use_container_width=True)
    cab = d.assign(cabin_known=d["Cabin"].notna())
    st.plotly_chart(px.bar(cab.groupby("cabin_known")["Survived"].mean().reset_index(),
                           x="cabin_known", y="Survived",
                           labels={"Survived": "Survival rate"}), use_container_width=True)
    st.info(findings.get("insight_3",
            "Cabin is ~77% missing and MNAR: the absence tracks class and record-keeping. "
            "Dropping it discards signal, so the model keeps a cabin_known indicator."))

with tabs[2]:
    st.plotly_chart(px.box(d, x="Pclass", y="Fare", color="Survived", points=False),
                    use_container_width=True)
    st.plotly_chart(px.histogram(d.dropna(subset=["Age"]), x="Age", color="Survived",
                                 nbins=40, barmode="overlay", opacity=0.7),
                    use_container_width=True)
    st.info(findings.get("insight_4",
            "The under-10 bump is the reason the Master title is extracted from Name: "
            "it isolates boys, who behave nothing like adult men."))

with tabs[3]:
    st.subheader("Score a passenger")
    st.caption("This posts JSON to the API container. No model is loaded here.")
    f1, f2 = st.columns(2)
    name = f1.text_input("Name", "Braund, Mr. Owen Harris")
    pcl = f1.selectbox("Class", [1, 2, 3], index=2)
    sx = f1.selectbox("Sex", ["male", "female"])
    age = f1.slider("Age", 0.0, 80.0, 29.0)
    sib = f2.number_input("Siblings / spouses", 0, 10, 1)
    par = f2.number_input("Parents / children", 0, 10, 0)
    fare = f2.number_input("Fare", 0.0, 600.0, 7.25)
    embk = f2.selectbox("Embarked", ["S", "C", "Q"])
    cabin = f2.text_input("Cabin (blank if none)", "")

    if st.button("Score", type="primary"):
        payload = {"Name": name, "Pclass": pcl, "Sex": sx, "Age": age,
                   "SibSp": int(sib), "Parch": int(par), "Fare": fare,
                   "Embarked": embk, "Cabin": cabin or None, "Ticket": "UNKNOWN"}
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if r.ok:
                res = r.json()
                a, b, c = st.columns(3)
                a.metric("Survival probability", f"{res['survival_probability']:.1%}")
                b.metric("Risk band", res["risk_band"])
                c.metric("Decision", res["decision"])
                st.caption(f"Threshold {res['threshold_used']} · "
                           f"{res['model_name']} v{res['model_version']}")
                with st.expander("Raw API response"):
                    st.json(res)
            else:
                st.error(f"{r.status_code}: {r.text}")
        except requests.RequestException as e:
            st.error(f"Could not reach the API: {e}")

with tabs[4]:
    info = api_get("/model-info")
    if info:
        m = info.get("metrics", {})
        a, b, c, dd = st.columns(4)
        a.metric("Test AUC", m.get("test_auc"))
        b.metric("Test F1", m.get("test_f1"))
        c.metric("Precision", m.get("test_precision"))
        dd.metric("Recall", m.get("test_recall"))

        leak = info.get("leakage_experiment", {})
        if leak:
            st.subheader("Leakage experiment")
            st.write(f"Same model, same split. The only change is when the encoder "
                     f"and scaler were fitted.")
            l1, l2, l3 = st.columns(3)
            l1.metric("Leaky test AUC", leak.get("leaky_test_auc"))
            l2.metric("Correct test AUC", leak.get("correct_test_auc"))
            l3.metric("Inflation", f"+{leak.get('inflation')}")
            st.warning(f"Leaked via: {leak.get('what_leaked')}. The leaky number is "
                       f"what a careless notebook would report; the correct one is "
                       f"what production would actually deliver.")
        st.json(info.get("cv_results", {}))
    else:
        st.info("Start the API to see the model card.")
