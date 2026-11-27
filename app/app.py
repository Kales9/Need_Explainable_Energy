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

st.set_page_config(page_title="Household Energy Estimator", page_icon="🏠", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT / 'app' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

FUEL_COLOUR = {"gas": ("var(--gas)", "var(--gas-soft)"), "electricity": ("var(--elec)", "var(--elec-soft)")}
ICONS = {
    "gas": '<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true"><path fill="#5B9BFF" d="M12 2c1 3.5 5 6 5 11a5 5 0 0 1-10 0c0-2.2 1-3.8 2.2-5 .2 1.6 1 2.6 2 3 0-3.4-.6-6.2.8-9z"/></svg>',
    "electricity": '<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true"><path fill="#FFB020" d="M13.5 2 5 13.5h6L10 22l9-12h-6.2z"/></svg>',
}
BRAND_ICON = ('<svg width="34" height="34" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 11 12 4l9 7v9H3z" '
                'fill="#FF8A3D" stroke="#FFFFFF" stroke-width="1.6" stroke-linejoin="round"/>'
                '<path d="M12.8 9 9.5 14h2.6l-.8 4 3.3-5h-2.6z" fill="#FFFFFF"/></svg>')
LESS_RELIABLE = 1.15  # error ratio to the median property type that triggers a warning
PROP_TYPES = ["Detached", "Semi detached", "End terrace", "Mid terrace", "Bungalow", "Flat"]
SECTIONS = ["Estimate", "Insights", "About"]
LINE_ICONS = {
    "home": '<path d="M3 10.5 12 3l9 7.5V21H3z"/><path d="M9.5 21v-6h5v6"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/>',
    "bulb": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.6 10.8c.7.6 1.1 1.3 1.1 2.2h5c0-.9.4-1.6 1.1-2.2A6 6 0 0 0 12 3z"/>',
}
HERO_ART = """<svg class="art" viewBox="0 0 360 360" aria-hidden="true">
<defs>
<radialGradient id="halo" cx="50%" cy="55%" r="50%"><stop offset="0" stop-color="#FF8A3D" stop-opacity=".35"/><stop offset="1" stop-color="#FF8A3D" stop-opacity="0"/></radialGradient>
<linearGradient id="roof" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFB347"/><stop offset="1" stop-color="#FF6A00"/></linearGradient>
<linearGradient id="wall" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2A2A32"/><stop offset="1" stop-color="#18181D"/></linearGradient>
</defs>
<circle cx="180" cy="180" r="160" fill="url(#halo)"/>
<g class="orbit"><circle cx="180" cy="180" r="138" fill="none" stroke="rgba(255,255,255,.12)" stroke-dasharray="3 9"/><circle cx="318" cy="180" r="7" fill="#FFB347"/></g>
<rect x="92" y="150" width="176" height="122" rx="8" fill="url(#wall)" stroke="rgba(255,255,255,.14)"/>
<path d="M76 158 180 76l104 82" fill="none" stroke="url(#roof)" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="222" y="92" width="22" height="40" rx="3" fill="#24242B" stroke="rgba(255,255,255,.14)"/>
<path class="flame" d="M233 86c-6-7-3-13 0-20 1 5 7 8 7 14a7 7 0 0 1-7 6z" fill="#FF8A3D"/>
<rect class="win" x="114" y="174" width="40" height="34" rx="5" fill="#FFD27A"/>
<rect class="win w2" x="206" y="174" width="40" height="34" rx="5" fill="#FFD27A"/>
<rect x="162" y="214" width="36" height="58" rx="5" fill="#FF8A3D"/>
<circle cx="190" cy="244" r="2.6" fill="#111114"/>
<path class="bolt" d="M70 214 54 240h12l-4 22 18-30H68z" fill="#FBBF24"/>
<path class="drop" d="M300 228c5 8 10 12 10 19a10 10 0 0 1-20 0c0-7 5-11 10-19z" fill="#60A5FA"/>
<rect x="60" y="272" width="240" height="3" rx="1.5" fill="rgba(255,255,255,.12)"/>
</svg>"""
BADGES = [("⚡", "Real-time"), ("🔍", "Explainable"), ("🔒", "Private")]
DEFAULTS = {"prop_type": "Semi detached", "floor": 2, "age": 2, "conservatory": "No", "epc": 3,
            "heating": "Mains gas", "li": 0, "cwi": 0, "pv": 0, "region": "West Midlands", "tax": 3, "imd": 3}
YES_NO = ["No / not known", "Yes"]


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


def yes_no(label, default, help_text=None):
    return int(st.radio(label, YES_NO, index=default, horizontal=True, help=help_text) == "Yes")


def go(section: str | None = None, view: str | None = None):
    """Navigation callback: open the main application at a section and, optionally, an Estimate view."""
    st.session_state.page = "app"
    if section:
        st.session_state.section = section
    if view:
        st.session_state.view = view


def go_home():
    st.session_state.page = "welcome"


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
<div class="meter" style="--accent:{strong}">
  <div class="fuel">{ICONS[target]}{target.capitalize()} per year</div>
  <div class="value">{kwh(result['prediction'])}<small>kWh</small></div>
  <div class="sub">About 8 in 10 similar homes use between {kwh(result['low'])} and {kwh(result['high'])} kWh.</div>
  <div class="scale">
    <div class="track"></div>
    <div class="band" style="left:{pos(result['low'])};width:{pos(result['high'] - result['low'])};background:{strong};opacity:.55"></div>
    <div class="avg" style="left:{pos(result['average_home'])}"></div>
    <div class="pin" style="left:{pos(result['prediction'])}"></div>
    <div class="lbl" style="left:{pos(result['prediction'])}">this home</div>
    <div class="lbl below" style="left:{pos(result['low'])}">{kwh(result['low'])}</div>
    <div class="lbl below" style="left:{pos(result['high'])}">{kwh(result['high'])}</div>
  </div>
  <div class="note">Shaded: range for 8 in 10 similar homes. Small tick: average home in the data ({kwh(result['average_home'])} kWh).</div>
  {caution}
</div>"""


def summary_html(results: dict) -> str:
    """Plain-language comparison with the average home and the main reasons."""
    chips, reasons = [], []
    for target, r in results.items():
        diff = 100 * (r["prediction"] / r["average_home"] - 1)
        if abs(diff) < 5:
            cls, text = "same", "about the same as the average home"
        else:
            cls = "up" if diff > 0 else "down"
            text = f"{abs(diff):.0f}% {'more' if diff > 0 else 'less'} than the average home"
        chips.append(f'<span class="chip {cls}">{ICONS[target]}{target.capitalize()}: {text}</span>')
    first = next(iter(results.values()))["effects"].head(3)
    for _, e in first.iterrows():
        name, _, value = e["label"].partition(": ")
        up = e["effect_%"] > 0
        reasons.append(f'<li>{html.escape(name)} <i>({html.escape(str(value))})</i> '
                       f'<b class="{"up" if up else "down"}">{"raises" if up else "lowers"} it by {abs(e["effect_%"]):.0f}%</b></li>')
    fuel = next(iter(results))
    return (f'<div class="summary"><h3>In short</h3><div class="chips">{"".join(chips)}</div>'
            f'<ul class="why"><li><b>Main reasons for the {fuel} estimate:</b></li>{"".join(reasons)}</ul></div>')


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
<div class="stat" style="--accent:{strong}">
  <div class="fuel">{ICONS[target]}{target.capitalize()}</div>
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
def page_welcome(meta):
    n_homes = meta["gas"]["n_train"] + meta["gas"]["n_test"]
    st.markdown(f"""<div class="orbs" aria-hidden="true"><i></i><i></i><i></i></div>
<div class="welcome"><div class="intro">
<div class="hello fx" style="--d:0"><span class="wave" role="img" aria-label="waving hand">👋</span><span class="pulse">Welcome</span></div>
<h1 class="fx" style="--d:1">Find out how much energy a home uses, and why.</h1>
<p class="lede fx" style="--d:2">Answer a few simple questions about a home in England or Wales. The estimator
predicts its yearly gas and electricity use and shows which characteristics push the estimate up or down.</p>
</div><div class="fx" style="--d:2">{HERO_ART}</div></div>
<div class="features">
<div class="feature glass fx" style="--d:3"><span class="ic"><svg viewBox="0 0 24 24" aria-hidden="true">{LINE_ICONS["home"]}</svg></span><h4>Describe</h4><p>13 easy questions about the building, heating and location.</p></div>
<div class="feature glass fx" style="--d:4"><span class="ic"><svg viewBox="0 0 24 24" aria-hidden="true">{LINE_ICONS["chart"]}</svg></span><h4>Estimate</h4><p>Yearly gas and electricity in kWh, with a range for 8 in 10 similar homes.</p></div>
<div class="feature glass fx" style="--d:5"><span class="ic"><svg viewBox="0 0 24 24" aria-hidden="true">{LINE_ICONS["bulb"]}</svg></span><h4>Understand</h4><p>See what raises or lowers the estimate, in plain percentages.</p></div>
</div>
<div class="facts fx" style="--d:6"><div class="glass"><b>{n_homes:,}</b><span>real homes behind the gas model</span></div>
<div class="glass"><b>2023</b><span>metered gas and electricity readings</span></div>
<div class="glass"><b>&lt; 0.1 s</b><span>per estimate</span></div></div>""", unsafe_allow_html=True)
    with st.container(key="cta"):
        c1, c2, _ = st.columns([1.1, 1, 2.2])
        c1.button("Get started", type="primary", on_click=go, args=("Estimate", "form"), width="stretch")
        c2.button("See insights", on_click=go, args=("Insights",), width="stretch")


def page_form(meta):
    v = st.session_state.get("form", DEFAULTS)
    st.markdown('<div class="page-head"><p class="step">Step 1 of 2</p><h1>Describe the home</h1>'
                '<p class="lede">Choose the options that best match the home. If you are not sure, leave the '
                'default answer.</p></div>', unsafe_allow_html=True)
    with st.form("home"):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="qhead"><span>1</span>The building</div>', unsafe_allow_html=True)
            prop_type = st.selectbox("Property type", PROP_TYPES, index=PROP_TYPES.index(v["prop_type"]))
            floor = choice("Floor area", VALUE_LABELS["FLOOR_AREA_BAND"], v["floor"])
            age = choice("When was it built?", VALUE_LABELS["PROP_AGE_BAND"], v["age"])
            cons_opts = ["No", "Yes", "Unknown"]
            conservatory = st.radio("Conservatory", cons_opts, index=cons_opts.index(v["conservatory"]), horizontal=True)
        with c2:
            st.markdown('<div class="qhead"><span>2</span>Heating and efficiency</div>', unsafe_allow_html=True)
            epc_options = {k: VALUE_LABELS["EPC_SCORE"][k] for k in (5, 4, 3, 2, 1)} | {0: "No EPC / not known"}
            epc = choice("EPC rating", epc_options, v["epc"])
            heat_opts = ["Mains gas", "Other (electric, oil, etc.)"]
            heating = st.radio("Main heating fuel", heat_opts, index=heat_opts.index(v["heating"]), horizontal=True)
            li = yes_no("Loft insulation installed through a government scheme", v["li"],
                        "Recorded in NEED for schemes since 2000. 'No' includes homes insulated privately.")
            cwi = yes_no("Cavity wall insulation installed through a government scheme", v["cwi"],
                         "Recorded in NEED for schemes since 2000.")
            pv = yes_no("Solar panels (PV)", v["pv"])
        with c3:
            st.markdown('<div class="qhead"><span>3</span>Location</div>', unsafe_allow_html=True)
            regions = meta["gas"]["categories"]["REGION"]
            region = st.selectbox("Region", regions, index=regions.index(v["region"]))
            tax = choice("Council tax band", VALUE_LABELS["COUNCIL_TAX_BAND"], v["tax"])
            imd = choice("Area deprivation (IMD quintile)", VALUE_LABELS["IMD_BAND"], v["imd"],
                         "Index of Multiple Deprivation of the area, in five equal groups.")
        submitted = st.form_submit_button("Estimate energy use", type="primary")
    st.markdown('<div class="hint">Nothing you enter is stored. Estimates describe typical homes with these '
                'characteristics.</div>', unsafe_allow_html=True)
    if submitted:
        st.session_state.form = {"prop_type": prop_type, "floor": floor, "age": age, "conservatory": conservatory,
                                 "epc": epc, "heating": heating, "li": li, "cwi": cwi, "pv": pv,
                                 "region": region, "tax": tax, "imd": imd}
        st.session_state.view = "results"
        st.rerun()


def page_results(meta, models):
    v = st.session_state.form
    answers = {
        "PROP_TYPE": v["prop_type"], "PROP_AGE_BAND": v["age"], "FLOOR_AREA_BAND": v["floor"],
        "COUNCIL_TAX_BAND": v["tax"], "NO_EPC": int(v["epc"] == 0), "EPC_SCORE": v["epc"] or 3,
        "IMD_BAND": v["imd"], "REGION": v["region"], "CONSERVATORY": v["conservatory"], "LI_FLAG": v["li"],
        "CWI_FLAG": v["cwi"], "PV_FLAG": v["pv"], "MAIN_HEAT_FUEL_GAS": int(v["heating"] == "Mains gas"),
    }
    results = {}
    for target in config.TARGETS:
        if target == "gas" and not answers["MAIN_HEAT_FUEL_GAS"]:
            continue
        bundle, explainer = models[target]
        X = make_input(answers, meta[target]["features"])
        results[target] = predict_home(bundle, meta[target], X, explainer)

    desc = (f'{v["prop_type"]} · {VALUE_LABELS["FLOOR_AREA_BAND"][v["floor"]]} · built '
            f'{VALUE_LABELS["PROP_AGE_BAND"][v["age"]]} · {v["region"]}')
    st.markdown(f'<div class="page-head"><p class="step">Step 2 of 2</p><h1>Your estimate</h1>'
                f'<p class="lede">{html.escape(desc)}</p></div>', unsafe_allow_html=True)
    st.button("← Change answers", on_click=go, args=("Estimate", "form"))
    st.markdown(summary_html(results), unsafe_allow_html=True)
    cols = st.columns(2, gap="medium")
    with cols[0]:
        if "gas" in results:
            st.markdown(meter_html("gas", results["gas"], meta["gas"], v["prop_type"]), unsafe_allow_html=True)
        else:
            st.markdown('<div class="meter off" style="--accent:var(--gas)"><div class="fuel">'
                        f'{ICONS["gas"]}Gas per year</div><div class="value">Not estimated</div><div class="sub">The gas model covers '
                        'only homes heated by mains gas.</div></div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown(meter_html("electricity", results["electricity"], meta["electricity"], v["prop_type"]),
                    unsafe_allow_html=True)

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
    st.button("See what drives energy use across all homes →", on_click=go, args=("Insights",))


def page_estimate(meta, models):
    if st.session_state.get("view") == "results" and "form" in st.session_state:
        page_results(meta, models)
    else:
        page_form(meta)


def page_insights(meta):
    fig = config.FIGURES_DIR
    st.markdown('<div class="page-head"><h1>What drives household energy use?</h1>'
                '<p class="lede">How accurate the models are, and what they learned, measured on homes they never '
                'saw during training.</p></div>', unsafe_allow_html=True)

    cols = st.columns(2, gap="medium")
    for col, target in zip(cols, config.TARGETS):
        col.markdown(stat_html(target, meta[target]), unsafe_allow_html=True)
    st.write("")

    st.markdown('<div class="callout"><b>Accuracy is moderate.</b> NEED describes the building but not the people in it '
                '(occupancy, habits, thermostat settings), which explain much of the remaining variation.</div>',
                unsafe_allow_html=True)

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
    st.markdown("""<div class="page-head"><h1>About this tool</h1>
<p class="lede">A research prototype showing how explainable machine learning can estimate household energy use
from property characteristics.</p></div>
<div class="about">
<div class="card"><h3>Purpose</h3><p>Developed for the MSc Data Science and Computational Intelligence Individual
Research Project (7005SCN), Coventry University.</p></div>
<div class="card"><h3>Data</h3><p>National Energy Efficiency Data-Framework (NEED) Anonymised Dataset 2025, Department
for Energy Security and Net Zero: 50,000-property sample for England and Wales, 2023 consumption. Only consumption
records validated by DESNZ (flag V) were used. Contains public sector information licensed under the Open Government
Licence v3.0.</p></div>
<div class="card"><h3>Models</h3><p>LightGBM gradient boosting, selected by 5-fold cross-validation from Linear
Regression, Random Forest, XGBoost and LightGBM. Explanations use SHAP (TreeSHAP).</p></div>
<div class="card"><h3>Ethics and privacy</h3><p>Anonymised secondary data only; no personal data are collected or
stored by this tool. Approved by Coventry University ethics (P197017).</p></div>
<div class="card wide"><h3>Limitations</h3><ul>
<li>Estimates describe typical homes with similar characteristics, not a specific household.</li>
<li>NEED does not record occupancy or behaviour, so individual homes can differ widely from the estimate.</li>
<li>Insulation questions refer only to measures installed through government schemes since 2000.</li>
<li>Effects shown are associations learned from data, not guaranteed savings from changing a characteristic.</li>
<li>Not financial or energy advice.</li></ul></div>
</div>""", unsafe_allow_html=True)


def header():
    """Brand and decorative badges; the badges are visual only and trigger no action."""
    badges = "".join(f'<span class="badge"><span aria-hidden="true">{icon}</span>{text}</span>' for icon, text in BADGES)
    st.markdown(f'<header class="topbar glass"><div class="brand">{BRAND_ICON}<b>Household Energy Estimator</b></div>'
                f'<div class="badges" aria-hidden="true">{badges}</div></header>', unsafe_allow_html=True)


meta, models = load_models()
st.session_state.setdefault("page", "welcome")
st.session_state.setdefault("section", "Estimate")
if st.session_state.page == "welcome":
    page_welcome(meta)
else:
    with st.container(key="main"):
        header()
        with st.container(key="tabs"):
            section = st.radio("Section", SECTIONS, key="section", horizontal=True, label_visibility="collapsed")
        if section == "Estimate":
            page_estimate(meta, models)
        elif section == "Insights":
            page_insights(meta)
        else:
            page_about()
        st.button("← Back to welcome", on_click=go_home, key="home")
st.markdown('<p class="foot">NEED Anonymised Dataset 2025, Department for Energy Security and Net Zero. '
            'Open Government Licence v3.0.</p>', unsafe_allow_html=True)
