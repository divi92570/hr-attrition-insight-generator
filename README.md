# HR Attrition Insight Generator (AI-06)

Upload an employee CSV, get an attrition dashboard and an AI-written, data-backed briefing for leadership.
All numbers are computed in pandas; the Groq model (openai/gpt-oss-20b) only writes the narrative.

## Setup
1. `pip install -r requirements.txt`
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your `GROQ_API_KEY`
   (or set the `GROQ_API_KEY` environment variable).
3. `python make_sample_data.py` (a sample CSV is already included in `data/`).
4. `streamlit run app.py`

## Input columns
emp_id, department, years_at_company, monthly_income (INR), overtime (Yes/No),
job_satisfaction (1-4), attrition (Yes/No; Yes = left the company)

## Notes
- Groups with fewer than MIN_GROUP_SIZE (5) employees are marked "low sample" and never named as a top risk.
- Invalid rows are dropped with a warning showing how many and why.

## app link
[app link](https://hr-attrition-insight-generator-lwcukdmtvad6nhswaaaibz.streamlit.app/)
