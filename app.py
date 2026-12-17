import json
import os
import re

import pandas as pd
import streamlit as st
from groq import Groq

# ---------- Constants ----------
MIN_GROUP_SIZE = 5  # groups smaller than this are "low sample"
MODEL = "openai/gpt-oss-20b"
SAMPLE_PATH = "data/employee_attrition.csv"
REQUIRED_COLS = ["emp_id", "department", "years_at_company", "monthly_income",
                 "overtime", "job_satisfaction", "attrition"]

st.set_page_config(page_title="HR Attrition Insight Generator", layout="wide")
st.title("HR Attrition Insight Generator")


# ---------- API key ----------
def get_api_key():
    key = None
    try:  # a missing secrets.toml can raise an error
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GROQ_API_KEY")


API_KEY = get_api_key()
if not API_KEY:
    st.error("GROQ_API_KEY not found. Add it to .streamlit/secrets.toml or set it as an environment variable.")
    st.stop()


# ---------- Load data ----------
use_sample = st.checkbox("Use sample data")
uploaded = st.file_uploader("Upload employee_attrition.csv", type=["csv"])

if use_sample:
    if not os.path.exists(SAMPLE_PATH):
        st.error(f"Sample file not found at {SAMPLE_PATH}.")
        st.stop()
    source = SAMPLE_PATH
elif uploaded is not None:
    source = uploaded
else:
    st.info("Upload a CSV or tick 'Use sample data' to begin.")
    st.stop()

try:
    # read everything as text so we can validate ourselves
    raw = pd.read_csv(source, dtype=str, keep_default_na=False)
except pd.errors.EmptyDataError:
    st.error("The file is empty.")
    st.stop()
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

if raw.empty:
    st.error("The file has no data rows.")
    st.stop()

raw.columns = [c.strip().lower() for c in raw.columns]
missing = [c for c in REQUIRED_COLS if c not in raw.columns]
if missing:
    st.error(f"Missing required column(s): {', '.join(missing)}")
    st.stop()

st.subheader("Data preview")
st.dataframe(raw[REQUIRED_COLS].head(20), use_container_width=True)


# ---------- Validate / clean ----------
def clean_data(raw_df):
    df = raw_df[REQUIRED_COLS].copy()
    for c in ["emp_id", "department", "overtime", "attrition", "job_satisfaction"]:
        df[c] = df[c].astype(str).str.strip()
    yes_no = {"yes": "Yes", "no": "No"}
    df["overtime"] = df["overtime"].str.lower().map(yes_no)
    df["attrition"] = df["attrition"].str.lower().map(yes_no)
    df["job_satisfaction"] = pd.to_numeric(df["job_satisfaction"], errors="coerce")
    df["years_at_company"] = pd.to_numeric(df["years_at_company"], errors="coerce")
    df["monthly_income"] = pd.to_numeric(df["monthly_income"], errors="coerce")

    # each row is counted once, under the first rule it fails
    checks = [
        ("blank emp_id or department", lambda d: (d["emp_id"] == "") | (d["department"] == "")),
        ("overtime is not Yes/No", lambda d: d["overtime"].isna()),
        ("attrition is not Yes/No", lambda d: d["attrition"].isna()),
        ("job_satisfaction is not a whole number 1-4", lambda d: ~d["job_satisfaction"].isin([1, 2, 3, 4])),
        ("duplicate emp_id (first one kept)", lambda d: d["emp_id"].duplicated(keep="first")),
    ]
    dropped = {}
    for reason, fn in checks:
        bad = fn(df)
        if bad.sum() > 0:
            dropped[reason] = int(bad.sum())
            df = df[~bad]
    df["job_satisfaction"] = df["job_satisfaction"].astype(int)
    return df.reset_index(drop=True), dropped


df, dropped = clean_data(raw)
if dropped:
    total = sum(dropped.values())
    reasons = "; ".join(f"{n} row(s): {r}" for r, n in dropped.items())
    st.warning(f"Dropped {total} invalid row(s) -> {reasons}")
if df.empty:
    st.error("No valid rows left after validation.")
    st.stop()


# ---------- Stats (all in pandas) ----------
def group_stats(data, col, order=None):
    g = data.groupby(col)["attrition"].agg(
        headcount="size", leavers=lambda s: int((s == "Yes").sum()))
    if order is not None:  # keeps empty groups visible
        g = g.reindex(order, fill_value=0)
    g.index.name = "group"
    g = g.reset_index()
    g["group"] = g["group"].astype(str)
    g["headcount"] = g["headcount"].astype(int)
    g["leavers"] = g["leavers"].astype(int)
    g["attrition_rate_pct"] = [
        round(l / h * 100, 1) if h > 0 else float("nan")
        for l, h in zip(g["leavers"], g["headcount"])
    ]
    g["low_sample"] = g["headcount"] < MIN_GROUP_SIZE
    return g


def with_status(g):
    out = g.copy()
    out["status"] = out["low_sample"].map({True: "low sample", False: ""})
    return out


def records(g):
    return json.loads(g.to_json(orient="records"))  # NaN -> null


dept = group_stats(df, "department")
ot = group_stats(df, "overtime", order=["Yes", "No"])
sat = group_stats(df, "job_satisfaction", order=[1, 2, 3, 4])

headcount = len(df)
leavers = int((df["attrition"] == "Yes").sum())
overall_rate = round(leavers / headcount * 100, 1) if headcount > 0 else 0.0

# department-level context the AI can use to explain drivers (also from pandas)
drivers = df.groupby("department").agg(
    overtime_pct=("overtime", lambda s: round((s == "Yes").mean() * 100, 1)),
    avg_job_satisfaction=("job_satisfaction", lambda s: round(s.mean(), 2)),
    avg_monthly_income_inr=("monthly_income", lambda s: round(s.mean(), 0)),
).reset_index().rename(columns={"department": "group"})
dept_full = dept.merge(drivers, on="group", how="left")

# highest-attrition department among NON-low-sample groups
eligible = dept[(~dept["low_sample"]) & (dept["headcount"] > 0)]
top_risk = None
if leavers > 0 and not eligible.empty:
    best = eligible.sort_values(["attrition_rate_pct", "leavers"], ascending=False).iloc[0]
    if best["attrition_rate_pct"] > 0:
        top_risk = {"name": best["group"], "headcount": int(best["headcount"]),
                    "leavers": int(best["leavers"]),
                    "attrition_rate_pct": float(best["attrition_rate_pct"])}

# ---------- Dashboard ----------
st.subheader("Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Headcount", headcount)
c2.metric("Leavers", leavers)
c3.metric("Overall attrition rate", f"{overall_rate}%")
c4.metric("Top-risk department",
          f"{top_risk['name']} ({top_risk['attrition_rate_pct']}%)" if top_risk else "None")
if leavers == 0:
    st.info("No leavers in this dataset, so every attrition rate is 0%.")


def show_section(title, g):
    st.subheader(title)
    left, right = st.columns(2)
    left.dataframe(with_status(g)[["group", "headcount", "leavers", "attrition_rate_pct",
                                   "low_sample", "status"]],
                   use_container_width=True, hide_index=True)
    right.bar_chart(g.set_index("group")["attrition_rate_pct"])
    if g["low_sample"].any():
        st.caption(f"Groups with fewer than {MIN_GROUP_SIZE} employees are marked 'low sample' "
                   "and their rates are unreliable.")


show_section("Attrition by department", dept)
show_section("Attrition by overtime", ot)
show_section("Attrition by job satisfaction level", sat)

with st.expander("Department context (overtime share, satisfaction, income)"):
    st.dataframe(drivers.rename(columns={"group": "department"}), hide_index=True)

# ---------- AI briefing ----------
facts = {
    "min_group_size": MIN_GROUP_SIZE,
    "overall": {"headcount": headcount, "leavers": leavers, "attrition_rate_pct": overall_rate},
    "top_risk_department": top_risk,
    "by_department": records(dept_full[dept_full["headcount"] > 0]),
    "by_overtime": records(ot[ot["headcount"] > 0]),
    "by_job_satisfaction": records(sat[sat["headcount"] > 0]),
}

SYSTEM_PROMPT = f"""You are an HR analytics assistant writing a briefing for leadership.
RULES:
1. Use ONLY the JSON data provided. Never compute, estimate or invent any number.
   Quote figures exactly as written in the data (same digits, no rounding or conversion).
2. Every contributing factor you name MUST cite the specific figures from the data that support it
   (e.g. a department's overtime_pct or avg_job_satisfaction compared with the overall pattern in
   by_overtime / by_job_satisfaction). If the data does not support a factor, do not mention it.
3. Describe factors as associations ("is associated with", "may be contributing"), never as proven causes.
4. Groups with low_sample = true (fewer than {MIN_GROUP_SIZE} employees) must NEVER be named as a risk
   or a concern. You may mention in data_caveats that such groups exist and were excluded.
5. top_risk_department is given in the data; use exactly that name, or null if it is null.
6. If there are zero leavers or no top risk, say so plainly and do not invent concerns.
Return ONLY a JSON object (no markdown) with this shape:
{{"headline": str,
 "overall_summary": str,
 "top_risk_department": str or null,
 "departments_of_concern": [{{"department": str,
     "factors": [{{"factor": str, "evidence": str}}]}}],
 "recommendations": [str],
 "data_caveats": [str]}}"""

NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text):
    return {float(m.replace(",", "")) for m in NUM_RE.findall(text)}


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def generate_briefing():
    client = Groq(api_key=API_KEY)
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Data:\n" + json.dumps(facts, indent=2)},
        ],
    )
    return parse_json(resp.choices[0].message.content)


st.subheader("AI leadership briefing")
if st.button("Generate AI briefing", type="primary"):
    try:
        with st.spinner("Asking the model..."):
            brief = generate_briefing()
    except Exception as e:
        st.error(f"AI briefing failed: {e}")
        st.stop()
    if not isinstance(brief, dict):
        st.error("The model returned an unexpected format. Please try again.")
        st.stop()

    # --- guardrails on the AI output ---
    unverified = numbers_in(json.dumps(brief)) - numbers_in(json.dumps(facts))
    if unverified:
        st.warning("Some numbers in the briefing do not match the computed data: "
                   + ", ".join(str(n) for n in sorted(unverified)) + ". Please verify before sharing.")
    ai_top = brief.get("top_risk_department")
    expected_top = top_risk["name"] if top_risk else None
    if ai_top != expected_top:
        st.warning(f"The AI named '{ai_top}' as top risk, but the computed top-risk department is "
                   f"'{expected_top}'. The computed value is authoritative.")
    allowed = set(eligible["group"])
    concerns = [c for c in brief.get("departments_of_concern", []) if isinstance(c, dict)]
    kept = [c for c in concerns if c.get("department") in allowed]
    if len(kept) < len(concerns):
        st.warning(f"Removed {len(concerns) - len(kept)} AI-named department(s) that were low-sample or unknown.")

    # --- display ---
    st.markdown(f"### {brief.get('headline', 'Attrition briefing')}")
    st.write(brief.get("overall_summary", ""))
    for c in kept:
        row = dept[dept["group"] == c["department"]].iloc[0]  # figures come from pandas
        st.markdown(f"**{c['department']}** - {row['attrition_rate_pct']}% attrition "
                    f"({row['leavers']} of {row['headcount']} employees left)")
        for f in c.get("factors", []):
            if isinstance(f, dict):
                st.markdown(f"- {f.get('factor', '')} - _{f.get('evidence', '')}_")
    if brief.get("recommendations"):
        st.markdown("**Recommendations**")
        for r in brief["recommendations"]:
            st.markdown(f"- {r}")
    if brief.get("data_caveats"):
        st.markdown("**Data caveats**")
        for r in brief["data_caveats"]:
            st.markdown(f"- {r}")
