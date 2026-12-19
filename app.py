import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Final Grade Predictor", layout="centered",
                   initial_sidebar_state="collapsed")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

# ---------------------------------------------------------------- styles
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,500&display=swap');

:root {
    --ink: #EAE8E1;
    --ink-soft: #B8B5AC;
    --muted: #8E8B82;
    --line: #2F302C;
    --paper: #141513;
    --card: #1C1D1A;
    --input-bg: #222320;
    --accent: #6E9E8C;
    --accent-soft: rgba(110, 158, 140, 0.25);
    --accent-hover: #82B3A0;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 780px; padding-top: 3.5rem; padding-bottom: 4rem; }

/* header */
.eyebrow {
    font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 0.9rem;
}
.title {
    font-family: 'Source Serif 4', Georgia, serif; font-weight: 400;
    font-size: 2.7rem; line-height: 1.1; color: var(--ink); margin: 0 0 1rem 0;
    letter-spacing: -0.01em;
}
.lead { font-size: 1.02rem; line-height: 1.65; color: var(--ink-soft); max-width: 620px; margin: 0 0 2.6rem 0; }

.section-label {
    font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--muted); margin: 0 0 0.4rem 0;
}

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 0.6rem 0; background: transparent; }
.stTabs [data-baseweb="tab"] p { font-size: 0.92rem; color: var(--muted); }
.stTabs [aria-selected="true"] p { color: var(--ink); font-weight: 500; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

/* inputs & labels */
[data-testid="stWidgetLabel"] p { font-size: 0.86rem; color: var(--ink-soft); }
[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background-color: var(--input-bg) !important;
    border-color: var(--line) !important;
    color: var(--ink) !important;
}
[data-testid="stNumberInput"] button {
    background-color: var(--input-bg) !important;
    color: var(--ink-soft) !important;
    border-color: var(--line) !important;
}
div[data-baseweb="slider"] div[role="slider"] {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
}

/* predict button */
.stButton > button[kind="primary"] {
    background: var(--accent); border: 1px solid var(--accent); color: #111210;
    border-radius: 6px; padding: 0.7rem 1rem; font-weight: 600; letter-spacing: 0.02em;
    margin-top: 1.2rem; transition: background 0.15s ease, border-color 0.15s ease;
}
.stButton > button[kind="primary"]:hover {
    background: var(--accent-hover); border-color: var(--accent-hover); color: #111210;
}

/* result */
.result {
    background: var(--card); border: 1px solid var(--line); border-radius: 8px;
    padding: 1.8rem 2rem 1.6rem 2rem; margin-top: 1.6rem;
}
.result .k { font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }
.result .grade {
    font-family: 'Source Serif 4', Georgia, serif; font-size: 3.6rem; line-height: 1;
    color: var(--ink); margin: 0.6rem 0 0.3rem 0;
}
.result .grade span { font-size: 1.3rem; color: var(--muted); margin-left: 0.3rem; }
.result .note { font-size: 0.92rem; color: var(--ink-soft); margin-top: 0.4rem; }
.scale { position: relative; height: 6px; background: #2A2B27; border-radius: 3px; margin: 1.8rem 0 0.5rem 0; }
.scale .range { position: absolute; top: 0; height: 6px; background: var(--accent-soft); border-radius: 3px; }
.scale .pass { position: absolute; top: -5px; width: 1px; height: 16px; background: #5A5850; }
.scale .dot {
    position: absolute; top: -5px; width: 16px; height: 16px; margin-left: -8px;
    border-radius: 50%; background: var(--accent); border: 3px solid var(--card);
    box-shadow: 0 0 0 1px var(--accent); box-sizing: border-box;
}
.ticks { position: relative; height: 1rem; font-size: 0.72rem; color: var(--muted); }
.ticks span { position: absolute; transform: translateX(-50%); }
.ticks span:first-child { transform: none; }
.ticks span:last-child { transform: translateX(-100%); }
.legend { font-size: 0.8rem; color: var(--muted); margin-top: 1.1rem; line-height: 1.55; }

.footer {
    margin-top: 3.5rem; padding-top: 1.2rem; border-top: 1px solid var(--line);
    font-size: 0.78rem; color: var(--muted); line-height: 1.6;
}
.footer code {
    background: var(--card); color: var(--ink-soft);
    padding: 0.12rem 0.35rem; border-radius: 4px; border: 1px solid var(--line);
}

@media (max-width: 640px) {
    .block-container { padding-top: 2rem; }
    .title { font-size: 2.1rem; }
    .result { padding: 1.4rem 1.3rem; }
    .result .grade { font-size: 3rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="eyebrow">Introduction to Machine Learning</div>
<div class="title">Final grade predictor</div>
<p class="lead">Enter a student's background and habits to predict their final grade (G3, on a
0&ndash;20 scale) in Portuguese class. The model is a Linear Regression trained on 634 students
and does not use earlier grades (G1, G2).</p>

<div class="section-label">Student profile</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- inputs
YES_NO = {"No": "no", "Yes": "yes"}
JOBS = {"At home": "at_home", "Health": "health", "Services": "services",
        "Teacher": "teacher", "Other": "other"}
EDU = {0: "None", 1: "Primary (4th grade)", 2: "5th to 9th grade",
       3: "Secondary", 4: "Higher education"}
STUDY = {1: "< 2 h", 2: "2–5 h", 3: "5–10 h", 4: "> 10 h"}
TRAVEL = {1: "< 15 min", 2: "15–30 min", 3: "30–60 min", 4: "> 1 h"}
REASONS = {"course": "Course offer", "home": "Close to home",
           "reputation": "Reputation", "other": "Other"}

tab_school, tab_student, tab_family, tab_free = st.tabs(
    ["Study and school", "Student", "Family", "Free time"])

with tab_school:
    c1, c2 = st.columns(2, gap="large")
    failures = c1.slider("Past class failures", 0, 3, 0)
    studytime = c2.select_slider("Weekly study time", options=list(STUDY), value=2,
                                 format_func=STUDY.get)
    absences = c1.number_input("Number of absences", 0, 93, 4)
    higher = c2.selectbox("Wants higher education", list(YES_NO), index=1)
    school = c1.selectbox("School", ["GP", "MS"],
                          format_func=lambda s: {"GP": "Gabriel Pereira (GP)",
                                                 "MS": "Mousinho da Silveira (MS)"}[s])
    schoolsup = c2.selectbox("Extra school support", list(YES_NO))
    famsup = c1.selectbox("Family educational support", list(YES_NO), index=1)
    paid = c2.selectbox("Paid extra classes", list(YES_NO))
    activities = c1.selectbox("Extra-curricular activities", list(YES_NO))
    reason = c2.selectbox("Reason for choosing school", list(REASONS), format_func=REASONS.get)
    traveltime = c1.select_slider("Travel time to school", options=list(TRAVEL), value=1,
                                  format_func=TRAVEL.get)
    nursery = c2.selectbox("Attended nursery school", list(YES_NO), index=1)

with tab_student:
    c1, c2 = st.columns(2, gap="large")
    sex = c1.selectbox("Sex", ["F", "M"], format_func=lambda s: {"F": "Female", "M": "Male"}[s])
    age = c2.slider("Age", 15, 22, 17)
    address = c1.selectbox("Home area", ["U", "R"],
                           format_func=lambda s: {"U": "Urban", "R": "Rural"}[s])
    internet = c2.selectbox("Internet at home", list(YES_NO), index=1)
    romantic = c1.selectbox("In a relationship", list(YES_NO))
    health = c2.slider("Health (1 very bad, 5 very good)", 1, 5, 4)

with tab_family:
    c1, c2 = st.columns(2, gap="large")
    Medu = c1.selectbox("Mother's education", list(EDU), index=2, format_func=EDU.get)
    Fedu = c2.selectbox("Father's education", list(EDU), index=2, format_func=EDU.get)
    Mjob = c1.selectbox("Mother's job", list(JOBS), index=4)
    Fjob = c2.selectbox("Father's job", list(JOBS), index=4)
    guardian = c1.selectbox("Guardian", ["mother", "father", "other"], format_func=str.capitalize)
    famsize = c2.selectbox("Family size", ["GT3", "LE3"],
                           format_func=lambda s: {"GT3": "More than 3", "LE3": "3 or fewer"}[s])
    Pstatus = c1.selectbox("Parents live", ["T", "A"],
                           format_func=lambda s: {"T": "Together", "A": "Apart"}[s])
    famrel = c2.slider("Family relationship quality (1–5)", 1, 5, 4)

with tab_free:
    c1, c2 = st.columns(2, gap="large")
    freetime = c1.slider("Free time after school (1–5)", 1, 5, 3)
    goout = c2.slider("Going out with friends (1–5)", 1, 5, 3)
    Dalc = c1.slider("Weekday alcohol use (1–5)", 1, 5, 1)
    Walc = c2.slider("Weekend alcohol use (1–5)", 1, 5, 2)

# ---------------------------------------------------------------- prediction
if st.button("Predict", type="primary", use_container_width=True):
    X = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address,
        "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
        "Mjob": JOBS[Mjob], "Fjob": JOBS[Fjob], "reason": reason, "guardian": guardian,
        "traveltime": traveltime, "studytime": studytime, "failures": failures,
        "schoolsup": YES_NO[schoolsup], "famsup": YES_NO[famsup], "paid": YES_NO[paid],
        "activities": YES_NO[activities], "nursery": YES_NO[nursery],
        "higher": YES_NO[higher], "internet": YES_NO[internet],
        "romantic": YES_NO[romantic], "famrel": famrel, "freetime": freetime,
        "goout": goout, "Dalc": Dalc, "Walc": Walc, "health": health,
        "absences": absences,
    }])
    grade = float(min(max(model.predict(X)[0], 0), 20))
    low, high = max(grade - 2, 0), min(grade + 2, 20)
    verdict = ("at or above the pass mark of 10" if grade >= 10
               else "below the pass mark of 10")

    def pct(v):
        return v / 20 * 100

    st.markdown(
        f"""
<div class="result">
  <div class="k">Predicted final grade (G3)</div>
  <div class="grade">{grade:.1f}<span>/ 20</span></div>
  <div class="note">Likely range {low:.1f} to {high:.1f}, {verdict}.</div>
  <div class="scale">
    <div class="range" style="left:{pct(low):.2f}%; width:{pct(high) - pct(low):.2f}%"></div>
    <div class="pass" style="left:50%"></div>
    <div class="dot" style="left:{pct(grade):.2f}%"></div>
  </div>
  <div class="ticks"><span style="left:0">0</span><span style="left:25%">5</span><span style="left:50%">10</span><span style="left:75%">15</span><span style="left:100%">20</span></div>
  <div class="legend">The shaded band shows &plusmn;2 points, the model's typical error.
  Treat the result as a rough estimate, not an exact score.</div>
</div>
""",
        unsafe_allow_html=True,
    )

st.markdown(
    """
<div class="footer">
Data: UCI Student Performance dataset, Portuguese course. The model is a scikit-learn pipeline
saved once to <code>model.joblib</code> and loaded by this app; it is not retrained on each visit.
</div>
""",
    unsafe_allow_html=True,
)