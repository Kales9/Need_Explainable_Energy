"""Streamlit application: explainable household energy predictions.

Gives real-time annual gas and electricity estimates for a home described by
its NEED characteristics, an 80% prediction range, and a SHAP explanation of
each estimate in plain percentages.

Run from the repository root (after `python -m src.predict`):
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import html
import pandas as pd
import shap
import streamlit as st

from src import config
from src.explain import READABLE, VALUE_LABELS, load_bundle
from src.predict import METADATA, make_input, predict_home

st.set_page_config(page_title="Household Energy Estimator", page_icon="⚡", layout="wide")
st.markdown(f"<style>{(ROOT / 'app' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

FUEL_COLOUR = {"gas": ("var(--gas)", "var(--gas-soft)"), "electricity": ("var(--elec)", "var(--elec-soft)")}
LESS_RELIABLE = 1.15  # error ratio to the median property type that triggers a warning
PROP_TYPES = ["Detached", "Semi detached", "End terrace", "Mid terrace", "Bungalow", "Flat"]


@st.cache_resource
def load_models():
    with open(METADATA) as f:
        meta = json.load(f)
    models = {}
    for target in config.TARGETS:
        bundle = load_bundle(target, meta[target]["model"])
        explainer = shap.TreeExplainer(bundle["model"].named_steps["model"])
        models[target] = (bundle, explainer)
    return meta, models


def choice(label, mapping, default, help_text=None):
    """Select box over a {code: label} mapping that returns the code."""
    keys = list(mapping)
    return st.selectbox(label, keys, index=keys.index(default), format_func=mapping.get, help=help_text)


def yes_no(label, help_text=None):
    return int(st.radio(label, ["No / not known", "Yes"], horizontal=True, help=help_text) == "Yes")


def kwh(v: float) -> str:
    return f"{v:,.0f}"


def meter_html(target: str, result: dict, meta: dict, prop_type: str) -> str:
    """Estimate card: value, 80% range on a scale, average-home tick, reliability note."""
    strong, soft = FUEL_COLOUR[target]
    top = max(result["high"], result["average_home"]) * 1.1
    pos = lambda v: f"{100 * v / top:.1f}%"
    by_type = pd.Series(meta["mae_pct_by_prop_type"])
    caution = ""
    if prop_type in by_type and by_type[prop_type] > LESS_RELIABLE * by_type.median():
        caution = (f'<div class="caution">Less certain for a {html.escape(prop_type.lower())}: the typical error for this '
                   f'property type is {by_type[prop_type]:.0f}% of average use, against {by_type.min():.0f}% '
                   f'for the best-predicted type.</div>')
    return f"""
<div class="meter">
  <div class="fuel"><span class="dot" style="background:{strong}"></span>{target.capitalize()} per year</div>
  <div class="value">{kwh(result['prediction'])}<small>kWh</small></div>
  <div class="sub">About 8 in 10 similar homes use between {kwh(result['low'])} and {kwh(result['high'])} kWh.</div>
  <div class="scale">
    <div class="track"></div>
    <div class="band" style="left:{pos(result['low'])};width:{pos(result['high'] - result['low'])};background:{strong};opacity:.35"></div>
    <div class="avg" style="left:{pos(result['average_home'])}"></div>
    <div class="pin" style="left:{pos(result['prediction'])}"></div>
    <div class="lbl" style="left:{pos(result['prediction'])}">this home</div>
    <div class="lbl below" style="left:{pos(result['low'])}">{kwh(result['low'])}</div>
    <div class="lbl below" style="left:{pos(result['high'])}">{kwh(result['high'])}</div>
  </div>
  <div class="note">Shaded: range for 8 in 10 similar homes. Small tick: average home in the data ({kwh(result['average_home'])} kWh).</div>
  {caution}
</div>"""


def effects_html(effects: pd.DataFrame, n: int = 8) -> str:
    """Diverging bars: how much each characteristic raises or lowers the estimate."""
    d = effects.head(n)
    scale = max(d["effect_%"].abs().max(), 1.0)
    rows = []
    for _, r in d.iterrows():
        name, _, value = r["label"].partition(": ")
        e = r["effect_%"]
        width = 50 * abs(e) / scale
        left = 50 if e > 0 else 50 - width
        colour = "var(--raise)" if e > 0 else "var(--lower)"
        rows.append(f'<div class="row"><div class="name"><b>{html.escape(name)}</b> {html.escape(str(value))}</div>'
                    f'<div class="bar"><div class="fill" style="left:{left:.1f}%;width:{width:.1f}%;background:{colour}"></div></div>'
                    f'<div class="pct" style="color:{colour}">{e:+.0f}%</div></div>')
    key = ('<div class="key"><span><i style="background:var(--raise)"></i>raises the estimate</span>'
           '<span><i style="background:var(--lower)"></i>lowers the estimate</span></div>')
    return f'<div class="effects">{"".join(rows)}{key}</div>'


def stat_html(target: str, m: dict) -> str:
    strong, _ = FUEL_COLOUR[target]
    return f"""
<div class="stat">
  <div class="fuel"><span class="dot" style="background:{strong}"></span>{target.capitalize()}</div>
  <dl>
    <div><dt>Typical error</dt><dd>{kwh(m['test_MAE'])}<small> kWh</small></dd></div>
    <div><dt>R²</dt><dd>{m['test_R2']:.2f}</dd></div>
    <div><dt>Range coverage</dt><dd>{100 * m['test_coverage']:.0f}%</dd></div>
  </dl>
</div>"""


def bars_html(rows: list[tuple[str, float, str]], colour: str, scale: float | None = None) -> str:
    """One-sided bars: (label, value, shown text) per row."""
    scale = scale or max(v for _, v, _ in rows)
    out = [f'<div class="row one"><div class="name">{name}</div><div class="bar"><div class="fill" '
           f'style="left:0;width:{100 * v / scale:.1f}%;background:{colour}"></div></div>'
           f'<div class="pct">{text}</div></div>' for name, v, text in rows]
    return f'<div class="effects">{"".join(out)}</div>'


# ---------------------------------------------------------------- pages
def page_estimate(meta, models):
    st.title("How much energy does this home use?")
    st.markdown('<p class="lede">Describe a home in England or Wales to estimate its yearly gas and electricity use, '
                'and see which characteristics push each estimate up or down.</p>', unsafe_allow_html=True)

    with st.form("home"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("The building")
            prop_type = st.selectbox("Property type", PROP_TYPES, index=1)
            floor = choice("Floor area", VALUE_LABELS["FLOOR_AREA_BAND"], 2)
            age = choice("When was it built?", VALUE_LABELS["PROP_AGE_BAND"], 2)
            conservatory = st.radio("Conservatory", ["No", "Yes", "Unknown"], horizontal=True)
        with c2:
            st.subheader("Efficiency")
            epc_options = {k: VALUE_LABELS["EPC_SCORE"][k] for k in (5, 4, 3, 2, 1)} | {0: "No EPC / not known"}
            epc = choice("EPC rating", epc_options, 3)
            gas_heating = st.radio("Main heating fuel", ["Mains gas", "Other (electric, oil, etc.)"], horizontal=True)
            li = yes_no("Loft insulation installed through a government scheme",
                        "Recorded in NEED for schemes since 2000. 'No' includes homes insulated privately.")
            cwi = yes_no("Cavity wall insulation installed through a government scheme",
                         "Recorded in NEED for schemes since 2000.")
            pv = yes_no("Solar panels (PV)")
        with c3:
            st.subheader("Location")
            region = st.selectbox("Region", meta["gas"]["categories"]["REGION"],
                                  index=meta["gas"]["categories"]["REGION"].index("West Midlands"))
            tax = choice("Council tax band", VALUE_LABELS["COUNCIL_TAX_BAND"], 3)
            imd = choice("Area deprivation (IMD quintile)", VALUE_LABELS["IMD_BAND"], 3,
                         "Index of Multiple Deprivation of the area, in five equal groups.")
        submitted = st.form_submit_button("Estimate energy use", type="primary")

    if not submitted:
        st.caption("Choose the home's characteristics, then select Estimate energy use.")
        return

    answers = {
        "PROP_TYPE": prop_type, "PROP_AGE_BAND": age, "FLOOR_AREA_BAND": floor, "COUNCIL_TAX_BAND": tax,
        "NO_EPC": int(epc == 0), "EPC_SCORE": epc if epc else 3, "IMD_BAND": imd, "REGION": region,
        "CONSERVATORY": conservatory, "LI_FLAG": li, "CWI_FLAG": cwi, "PV_FLAG": pv,
        "MAIN_HEAT_FUEL_GAS": int(gas_heating == "Mains gas"),
    }
    results = {}
    for target in config.TARGETS:
        if target == "gas" and not answers["MAIN_HEAT_FUEL_GAS"]:
            continue
        bundle, explainer = models[target]
        X = make_input(answers, meta[target]["features"])
        results[target] = predict_home(bundle, meta[target], X, explainer)

    st.write("")
    cols = st.columns(2, gap="medium")
    with cols[0]:
        if "gas" in results:
            st.markdown(meter_html("gas", results["gas"], meta["gas"], prop_type), unsafe_allow_html=True)
        else:
            st.markdown('<div class="meter off"><div class="fuel"><span class="dot" style="background:var(--gas)"></span>'
                        'Gas per year</div><div class="value">Not estimated</div><div class="sub">The gas model covers '
                        'only homes heated by mains gas.</div></div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown(meter_html("electricity", results["electricity"], meta["electricity"], prop_type), unsafe_allow_html=True)

    st.write("")
    st.subheader("What drives these estimates")
    st.caption("Each bar compares this home with an average home in the data. These are patterns the model "
               "learned from 2023 data, not guaranteed savings from changing a characteristic.")
    tabs = st.tabs([t.capitalize() for t in results])
    for tab, (target, result) in zip(tabs, results.items()):
        with tab:
            st.markdown(effects_html(result["effects"]), unsafe_allow_html=True)
            with st.expander("All characteristics"):
                show = result["effects"][["label", "effect_%"]].rename(
                    columns={"label": "Characteristic", "effect_%": "Effect on estimate (%)"})
                st.dataframe(show.round(1), hide_index=True, width="stretch")


def page_insights(meta):
    st.title("What drives household energy use?")
    fig = config.FIGURES_DIR
    st.markdown('<p class="lede">Results on the test set: homes the models never saw during training.</p>',
                unsafe_allow_html=True)

    cols = st.columns(2, gap="medium")
    for col, target in zip(cols, config.TARGETS):
        col.markdown(stat_html(target, meta[target]), unsafe_allow_html=True)
    st.write("")

    st.markdown("Accuracy is moderate. NEED describes the building but not the people in it "
                "(occupancy, habits, thermostat settings), which explain much of the remaining variation.")

    st.subheader("Which characteristics matter most")
    st.caption("Average size of each characteristic's effect on an estimate (mean absolute SHAP value, "
               "shown as a percentage). SHAP and permutation importance agree closely "
               "(Spearman ρ = 0.94 for gas, 0.85 for electricity).")
    cols = st.columns(2, gap="medium")
    for col, target in zip(cols, config.TARGETS):
        imp = pd.read_csv(fig / f"table10_shap_importance_{target}.csv").head(8)
        rows = [(f"<b>{html.escape(r['label'])}</b>", r["mean_abs_shap"], f"±{r['approx_effect_%']:.0f}%")
                for _, r in imp.iterrows()]
        col.markdown(f"**{target.capitalize()}**")
        col.markdown(bars_html(rows, FUEL_COLOUR[target][0]), unsafe_allow_html=True)

    st.subheader("Direction of effects")
    effects = pd.read_csv(fig / "table13_shap_effects_by_category.csv")
    by_label = {v: k for k, v in READABLE.items()}
    options = ["Floor area", "Property age", "Property type", "EPC rating", "Council tax band", "Region",
               "Cavity wall insulation (scheme)", "Loft insulation (scheme)"]
    chosen = st.selectbox("Characteristic", options)
    st.caption("Average effect of each category on the estimate, compared with an average home.")
    key = by_label[chosen]
    cols = st.columns(2, gap="medium")
    for col, target in zip(cols, config.TARGETS):
        d = effects[(effects["target"] == target) & (effects["feature"] == chosen)].copy()
        if d.empty:
            continue
        labels = VALUE_LABELS.get(key, {})
        d["name"] = d["category"].map(lambda c: str(labels.get(int(c), c)) if str(c).isdigit() else c)
        if key not in VALUE_LABELS:
            d = d.sort_values("effect_%")
        frame = pd.DataFrame({"label": list(d["name"]), "effect_%": d["effect_%"].to_numpy()})
        col.markdown(f"**{target.capitalize()}**")
        col.markdown(effects_html(frame, n=len(frame)), unsafe_allow_html=True)

    st.subheader("How reliable are estimates for different homes")
    st.caption("Typical error as a percentage of the average use of each property type. Shorter is better.")
    cols = st.columns(2, gap="medium")
    worst = max(max(meta[t]["mae_pct_by_prop_type"].values()) for t in config.TARGETS)
    for col, target in zip(cols, config.TARGETS):
        g = sorted(meta[target]["mae_pct_by_prop_type"].items(), key=lambda kv: kv[1])
        rows = [(f"<b>{html.escape(k)}</b>", v, f"{v:.0f}%") for k, v in g]
        col.markdown(f"**{target.capitalize()}**")
        col.markdown(bars_html(rows, FUEL_COLOUR[target][0], scale=worst), unsafe_allow_html=True)
    st.caption("Estimates are least reliable for flats, for both gas and electricity.")


def page_about():
    st.title("About this tool")
    st.markdown("""
**Purpose.** A research prototype developed for the MSc Data Science and Computational Intelligence
Individual Research Project (7005SCN), Coventry University. It shows how explainable machine
learning can estimate household energy use from property characteristics.

**Data.** National Energy Efficiency Data-Framework (NEED) Anonymised Dataset 2025, Department for
Energy Security and Net Zero, 50,000-property sample for England and Wales, 2023 consumption.
Only consumption records validated by DESNZ (flag V) were used.
Contains public sector information licensed under the Open Government Licence v3.0.

**Models.** LightGBM gradient boosting, selected by 5-fold cross-validation from Linear Regression,
Random Forest, XGBoost and LightGBM. Explanations use SHAP (TreeSHAP).

**Ethics.** Anonymised secondary data only; no personal data are collected or stored by this tool.
Approved by Coventry University ethics (P197017).

**Limitations.**
- Estimates describe typical homes with similar characteristics, not a specific household.
- NEED does not record occupancy or behaviour, so individual homes can differ widely from the estimate.
- Insulation questions refer only to measures installed through government schemes since 2000.
- Effects shown are associations learned from data, not guaranteed savings from changing a characteristic.
- Not financial or energy advice.
""")


meta, models = load_models()
st.sidebar.markdown('<div class="brand">Household Energy Estimator<span>Explainable predictions from the '
                    'National Energy Efficiency Data-Framework</span></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Go to", ["Estimate", "Insights", "About"])
st.sidebar.caption("NEED Anonymised Dataset 2025, Open Government Licence v3.0")
if page == "Estimate":
    page_estimate(meta, models)
elif page == "Insights":
    page_insights(meta)
else:
    page_about()
