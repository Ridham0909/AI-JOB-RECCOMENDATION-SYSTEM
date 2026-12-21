import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import re
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Job Recommender",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  GLOBAL CSS  (dark-tech theme)
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg: #0a0e1a;
    --surface: #111827;
    --surface2: #1a2235;
    --border: #1f2d45;
    --accent: #6366f1;
    --accent2: #8b5cf6;
    --cyan: #06b6d4;
    --green: #10b981;
    --yellow: #f59e0b;
    --red: #ef4444;
    --text: #e2e8f0;
    --muted: #64748b;
}

/* ── App shell ── */
.stApp { background: var(--bg); font-family: 'Inter', sans-serif; color: var(--text); }
.block-container { padding: 1.5rem 2rem !important; max-width: 1400px; }

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h2 { color: var(--accent); font-size: 1rem; text-transform: uppercase; letter-spacing: .1em; }

/* ── Selectbox / Multiselect ── */
.stSelectbox > div > div, .stMultiSelect > div > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}

/* ── Slider ── */
.stSlider { color: var(--accent); }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: .9rem !important;
    padding: .55rem 1.4rem !important;
    transition: all .2s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,.35) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,.55) !important;
}

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
}

/* ── Progress bars ── */
.stProgress > div > div { background: linear-gradient(90deg, var(--accent), var(--cyan)); border-radius: 4px; }

/* ── Custom card ── */
.job-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: border-color .2s, transform .15s;
    position: relative;
    overflow: hidden;
}
.job-card:hover { border-color: var(--accent); transform: translateY(-2px); }
.job-card::before {
    content: "";
    position: absolute; left: 0; top: 0; bottom: 0;
    width: 4px;
    background: linear-gradient(180deg, var(--accent), var(--cyan));
    border-radius: 4px 0 0 4px;
}
.job-title { font-size: 1.15rem; font-weight: 700; color: #fff; margin-bottom: .3rem; }
.job-company { font-size: .9rem; color: var(--cyan); font-weight: 500; }
.job-meta { font-size: .8rem; color: var(--muted); margin-top: .4rem; }
.badge {
    display: inline-block;
    padding: .2rem .65rem;
    border-radius: 20px;
    font-size: .72rem;
    font-weight: 600;
    margin: .15rem .15rem 0 0;
}
.badge-green { background: rgba(16,185,129,.18); color: var(--green); border: 1px solid rgba(16,185,129,.3); }
.badge-blue  { background: rgba(99,102,241,.18);  color: #818cf8; border: 1px solid rgba(99,102,241,.3); }
.badge-yellow{ background: rgba(245,158,11,.15);  color: var(--yellow); border: 1px solid rgba(245,158,11,.3); }
.badge-red   { background: rgba(239,68,68,.15);   color: var(--red); border: 1px solid rgba(239,68,68,.3); }
.badge-cyan  { background: rgba(6,182,212,.15);   color: var(--cyan); border: 1px solid rgba(6,182,212,.3); }

/* ── Match score ring ── */
.score-ring {
    width: 60px; height: 60px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: .95rem;
    float: right; margin: -0.4rem -0.3rem .5rem 1rem;
}
.score-high   { background: rgba(16,185,129,.2);  border: 2.5px solid var(--green);  color: var(--green); }
.score-medium { background: rgba(245,158,11,.18); border: 2.5px solid var(--yellow); color: var(--yellow);}
.score-low    { background: rgba(99,102,241,.18); border: 2.5px solid var(--accent); color: #818cf8; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.8rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.hero h1 { font-size: 2.2rem; font-weight: 800; color: #fff; margin: 0; }
.hero h1 span { background: linear-gradient(90deg, var(--accent), var(--cyan)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: var(--muted); margin: .6rem 0 0; font-size: 1rem; }

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem; font-weight: 700; color: #fff;
    padding: .4rem 0 .8rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}
.section-header span { color: var(--accent); }

/* ── Skill match table ── */
.skill-match { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .6rem; }

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] { background: var(--surface2); border-radius: 10px; padding: .3rem; border: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { color: var(--muted) !important; border-radius: 8px; font-weight: 500; }
.stTabs [aria-selected="true"] { background: var(--accent) !important; color: #fff !important; }

/* ── Info boxes ── */
.info-box {
    background: rgba(99,102,241,.1);
    border: 1px solid rgba(99,102,241,.3);
    border-radius: 10px;
    padding: .8rem 1rem;
    font-size: .88rem;
    color: #a5b4fc;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  DATA LOADING  (cached)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(r"c:\Users\kevad\Downloads\archive (2)\ai_jobs.csv", low_memory=False)

    # ── Clean list columns (stored as "A; B; C" strings) ──
    list_cols = [
        "all_skills", "required_skills", "preferred_skills",
        "programming_languages", "ml_frameworks", "cloud_platforms",
        "databases", "generative_ai_tools", "mlops_tools",
        "ai_specializations", "soft_skills",
    ]
    for col in list_cols:
        df[col] = df[col].fillna("").astype(str).apply(
            lambda x: [s.strip() for s in x.split(";") if s.strip() and s.strip() != "nan"]
        )

    # ── Fill nulls for filter columns ──
    df["seniority_level"]  = df["seniority_level"].fillna("Not Specified")
    df["work_arrangement"] = df["work_arrangement"].fillna("unknown")
    df["country_name"]     = df["country_name"].fillna("Not Specified")
    df["job_category"]     = df["job_category"].fillna("Other")
    df["employment_type"]  = df["employment_type"].fillna("Not Specified")

    # ── Build a combined skill string per job for TF-IDF ──
    df["skill_text"] = df["all_skills"].apply(
        lambda lst: " ".join(s.replace(" ", "_").replace("/", "_") for s in lst)
    )

    # ── Salary ──
    df["annual_salary_mid_usd"] = pd.to_numeric(df["annual_salary_mid_usd"], errors="coerce")

    return df


@st.cache_resource(show_spinner=False)
def build_tfidf(df):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
    matrix = tfidf.fit_transform(df["skill_text"])
    return tfidf, matrix


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def skill_color(skill: str) -> str:
    tech_kws = ["python","sql","pytorch","tensorflow","aws","azure","gcp","docker","kubernetes",
                "java","javascript","scala","spark","hadoop","dbt","airflow","mlflow","kubeflow",
                "llm","transformer","bert","gpt","cuda","c++","rust","go","r","julia"]
    s = skill.lower()
    if any(k in s for k in tech_kws):
        return "badge-blue"
    soft_kws = ["communication","leadership","collaboration","problem","autonomy"]
    if any(k in s for k in soft_kws):
        return "badge-yellow"
    cloud_kws = ["cloud","aws","azure","gcp","google"]
    if any(k in s for k in cloud_kws):
        return "badge-cyan"
    return "badge-green"


def score_class(score: float) -> str:
    if score >= 0.60: return "score-high"
    if score >= 0.30: return "score-medium"
    return "score-low"


def salary_fmt(row) -> str:
    if pd.notna(row.get("annual_salary_mid_usd")):
        v = int(row["annual_salary_mid_usd"])
        return f"${v:,} / yr (USD)"
    return "Salary not disclosed"


def render_job_card(row, score: float, rank: int, matched: list[str]):
    pct = int(score * 100)
    sc  = score_class(score)

    seniority_badge = f'<span class="badge badge-yellow">{row["seniority_level"]}</span>' \
        if row["seniority_level"] != "Not Specified" else ""

    work_colors = {"remote":"badge-green","hybrid":"badge-cyan","onsite":"badge-blue"}
    work_badge = f'<span class="badge {work_colors.get(row["work_arrangement"],"badge-blue")}">'  \
                 f'{row["work_arrangement"].capitalize()}</span>'

    cat_badge  = f'<span class="badge badge-blue">{row["job_category"]}</span>'

    top_skills = row["all_skills"][:8]
    skill_html = "".join(
        f'<span class="badge {skill_color(s)}">{s}</span>' for s in top_skills
    )

    matched_html = "".join(
        f'<span class="badge badge-green">✓ {s}</span>' for s in matched[:6]
    )

    sal = salary_fmt(row)

    st.markdown(f"""
    <div class="job-card">
      <div class="score-ring {sc}">{pct}%</div>
      <div class="job-title">#{rank} &nbsp; {row['job_title']}</div>
      <div class="job-company">🏢 {row['company_name']} &nbsp;·&nbsp; 📍 {row.get('city','') or ''}{', ' if row.get('city') else ''}{row['country_name']}</div>
      <div style="margin-top:.5rem">{cat_badge}{seniority_badge}{work_badge}</div>
      <div class="job-meta" style="margin-top:.6rem">💰 {sal} &nbsp;|&nbsp; 📅 Posted: {str(row.get('date_posted',''))[:10] or 'N/A'} &nbsp;|&nbsp; 🔗 <a href="{row['source_url']}" target="_blank" style="color:#818cf8">View Posting</a></div>
      <div style="margin-top:.7rem; font-size:.8rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:.05em;">All Skills</div>
      <div class="skill-match">{skill_html}</div>
      {"<div style='margin-top:.6rem; font-size:.8rem; color:#10b981; font-weight:600; text-transform:uppercase; letter-spacing:.05em;'>✅ Your Matched Skills</div><div class='skill-match'>" + matched_html + "</div>" if matched else ""}
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  RECOMMENDATION ENGINE
# ─────────────────────────────────────────────
def recommend(
    df, tfidf, matrix,
    user_skills: list[str],
    seniority: list[str],
    work: list[str],
    countries: list[str],
    categories: list[str],
    top_n: int = 20,
):
    # 1. Build user skill vector
    user_text = " ".join(s.replace(" ", "_").replace("/", "_") for s in user_skills)
    if not user_text.strip():
        return pd.DataFrame(), []

    user_vec  = tfidf.transform([user_text])
    scores    = cosine_similarity(user_vec, matrix).flatten()

    # 2. Apply hard filters
    mask = pd.Series([True] * len(df), index=df.index)
    if "All" not in seniority:
        mask &= df["seniority_level"].isin(seniority)
    if "All" not in work:
        mask &= df["work_arrangement"].isin(work)
    if "All" not in countries:
        mask &= df["country_name"].isin(countries)
    if "All" not in categories:
        mask &= df["job_category"].isin(categories)

    filtered_idx   = df[mask].index
    filtered_scores = scores[filtered_idx]

    top_local = np.argsort(filtered_scores)[::-1][:top_n]
    top_idx   = filtered_idx[top_local]
    top_scores = filtered_scores[top_local]

    result = df.loc[top_idx].copy()
    result["_score"] = top_scores

    # 3. Compute matched skills per row
    user_set = set(s.lower() for s in user_skills)
    matched_per_row = []
    for _, row in result.iterrows():
        job_skills_lower = set(s.lower() for s in row["all_skills"])
        matched = [s for s in user_skills if s.lower() in job_skills_lower]
        matched_per_row.append(matched)

    return result, matched_per_row


# ─────────────────────────────────────────────
#  LOAD
# ─────────────────────────────────────────────
with st.spinner("⚡ Loading AI job market data..."):
    df = load_data()
    tfidf, matrix = build_tfidf(df)

# Gather unique values for filters
ALL_SKILLS    = sorted(set(s for lst in df["all_skills"] for s in lst if s))
ALL_COUNTRIES = ["All"] + sorted(df["country_name"].dropna().unique().tolist())
ALL_SENIORITY = ["All"] + sorted(df["seniority_level"].unique().tolist())
ALL_WORK      = ["All"] + sorted(df["work_arrangement"].unique().tolist())
ALL_CATEGORIES= ["All"] + sorted(df["job_category"].unique().tolist())


# ─────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🤖 AI Job <span>Recommender</span></h1>
  <p>NLP-powered · 36,250 real job postings · 39 countries · 466-skill vocabulary</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Get Recommendations", "📊 Market Insights", "🗂️ Browse All Jobs"])


# ═══════════════════════════════════════════════════════
#  TAB 1 — RECOMMENDER
# ═══════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 2.6], gap="large")

    # ── LEFT PANEL (inputs) ──────────────────────────────
    with col_left:
        st.markdown('<div class="section-header">🛠 Your <span>Profile</span></div>', unsafe_allow_html=True)

        # Quick-pick skill categories
        st.markdown("**Quick-add skill groups**")
        qcol1, qcol2 = st.columns(2)
        with qcol1:
            add_ml   = st.button("🧠 ML/DL Stack",   use_container_width=True)
            add_data = st.button("🗄️ Data Stack",    use_container_width=True)
        with qcol2:
            add_llm  = st.button("💡 LLM/GenAI",     use_container_width=True)
            add_ops  = st.button("⚙️ MLOps/Cloud",   use_container_width=True)

        # Pre-load quick picks into session state
        # All names must exactly match canonical names in ALL_SKILLS
        QUICK = {
            "ml":   ["Python", "PyTorch", "TensorFlow", "scikit-learn", "Distributed Training"],
            "data": ["Python", "SQL", "Apache Spark", "dbt", "Airflow", "Data Quality"],
            "llm":  ["Large Language Models", "LangChain", "LangGraph", "RAG", "Fine-tuning", "Prompt Engineering"],
            "ops":  ["Docker", "Kubernetes", "AWS", "Azure", "MLflow", "CI/CD Pipelines"],
        }

        if "user_skills" not in st.session_state:
            st.session_state["user_skills"] = []

        if add_ml:
            st.session_state["user_skills"] = list(set(st.session_state["user_skills"] + QUICK["ml"]))
        if add_data:
            st.session_state["user_skills"] = list(set(st.session_state["user_skills"] + QUICK["data"]))
        if add_llm:
            st.session_state["user_skills"] = list(set(st.session_state["user_skills"] + QUICK["llm"]))
        if add_ops:
            st.session_state["user_skills"] = list(set(st.session_state["user_skills"] + QUICK["ops"]))

        # Sanitize: drop any saved skills that no longer exist in the options list
        valid_defaults = [s for s in st.session_state["user_skills"] if s in ALL_SKILLS]
        st.session_state["user_skills"] = valid_defaults

        st.markdown("**Select your skills**")
        user_skills = st.multiselect(
            label="Skills",
            options=ALL_SKILLS,
            default=valid_defaults,
            placeholder="Type to search skills…",
            label_visibility="collapsed",
        )
        st.session_state["user_skills"] = user_skills

        st.markdown("---")
        st.markdown('<div class="section-header">🔧 <span>Filters</span></div>', unsafe_allow_html=True)

        seniority_sel = st.multiselect(
            "Seniority Level",
            options=ALL_SENIORITY,
            default=["All"],
        )
        if not seniority_sel:
            seniority_sel = ["All"]

        work_sel = st.multiselect(
            "Work Arrangement",
            options=ALL_WORK,
            default=["All"],
        )
        if not work_sel:
            work_sel = ["All"]

        country_sel = st.multiselect(
            "Country",
            options=ALL_COUNTRIES,
            default=["All"],
        )
        if not country_sel:
            country_sel = ["All"]

        category_sel = st.multiselect(
            "Job Category",
            options=ALL_CATEGORIES,
            default=["All"],
        )
        if not category_sel:
            category_sel = ["All"]

        top_n = st.slider("Number of results", 5, 50, 15)

        st.markdown("---")
        run_btn = st.button("🚀 Find My Jobs", use_container_width=True)
        if st.button("🗑️ Clear Skills", use_container_width=True):
            st.session_state["user_skills"] = []
            st.rerun()

    # ── RIGHT PANEL (results) ────────────────────────────
    with col_right:
        if run_btn or ("results" in st.session_state):
            if run_btn:
                if not user_skills:
                    st.markdown('<div class="info-box">⚠️ Please select at least one skill to get recommendations.</div>', unsafe_allow_html=True)
                else:
                    with st.spinner("🔍 Finding best matches with TF-IDF cosine similarity…"):
                        results, matched_list = recommend(
                            df, tfidf, matrix,
                            user_skills, seniority_sel,
                            work_sel, country_sel, category_sel, top_n
                        )
                    st.session_state["results"]      = results
                    st.session_state["matched_list"] = matched_list
                    st.session_state["last_skills"]  = user_skills

            results      = st.session_state.get("results", pd.DataFrame())
            matched_list = st.session_state.get("matched_list", [])

            if results.empty:
                st.markdown('<div class="info-box">🔎 No jobs found for the selected filters. Try broadening your criteria.</div>', unsafe_allow_html=True)
            else:
                # ── Summary row ──
                avg_score = results["_score"].mean()
                top_score = results["_score"].max()
                n_salary  = results["annual_salary_mid_usd"].notna().sum()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("🎯 Jobs Found",   len(results))
                m2.metric("⭐ Top Match",    f"{int(top_score*100)}%")
                m3.metric("📈 Avg Match",    f"{int(avg_score*100)}%")
                m4.metric("💰 With Salary",  n_salary)

                st.markdown('<div class="section-header" style="margin-top:1rem">📋 Recommended <span>Jobs</span></div>', unsafe_allow_html=True)

                for rank, (_, row) in enumerate(results.iterrows(), 1):
                    matched = matched_list[rank - 1] if rank - 1 < len(matched_list) else []
                    render_job_card(row, row["_score"], rank, matched)
        else:
            st.markdown("""
            <div style="text-align:center; padding: 4rem 2rem; color: #334155;">
              <div style="font-size:4rem; margin-bottom:1rem;">🤖</div>
              <div style="font-size:1.3rem; font-weight:700; color:#94a3b8;">Select your skills & hit <span style="color:#6366f1">Find My Jobs</span></div>
              <div style="font-size:.9rem; margin-top:.5rem; color:#475569;">The AI will match you using NLP cosine similarity across 36,250 real postings</div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  TAB 2 — MARKET INSIGHTS
# ═══════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📊 AI Job Market <span>Insights</span></div>', unsafe_allow_html=True)

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Total Job Postings",  f"{len(df):,}")
    r1c2.metric("Countries Covered",   df["country_code"].nunique())
    r1c3.metric("Unique Companies",    df["company_name"].nunique())
    r1c4.metric("Unique Skills",       len(ALL_SKILLS))

    st.markdown("---")

    ins_col1, ins_col2 = st.columns(2)

    with ins_col1:
        st.markdown('<div class="section-header">🌍 Top <span>Countries</span></div>', unsafe_allow_html=True)
        top_countries = df["country_name"].value_counts().head(10).reset_index()
        top_countries.columns = ["Country", "Jobs"]
        st.bar_chart(top_countries.set_index("Country"), color="#6366f1")

    with ins_col2:
        st.markdown('<div class="section-header">💼 Jobs by <span>Category</span></div>', unsafe_allow_html=True)
        top_cats = df["job_category"].value_counts().head(10).reset_index()
        top_cats.columns = ["Category", "Jobs"]
        st.bar_chart(top_cats.set_index("Category"), color="#06b6d4")

    ins_col3, ins_col4 = st.columns(2)

    with ins_col3:
        st.markdown('<div class="section-header">🏠 Work <span>Arrangement</span></div>', unsafe_allow_html=True)
        work_dist = df["work_arrangement"].value_counts().reset_index()
        work_dist.columns = ["Arrangement", "Count"]
        st.bar_chart(work_dist.set_index("Arrangement"), color="#8b5cf6")

    with ins_col4:
        st.markdown('<div class="section-header">🎓 Seniority <span>Distribution</span></div>', unsafe_allow_html=True)
        sen_dist = df["seniority_level"].value_counts().reset_index()
        sen_dist.columns = ["Seniority", "Count"]
        st.bar_chart(sen_dist.set_index("Seniority"), color="#f59e0b")

    st.markdown("---")
    st.markdown('<div class="section-header">🏆 Top 20 Most In-Demand <span>Skills</span></div>', unsafe_allow_html=True)

    from collections import Counter
    skill_counter = Counter(s for lst in df["all_skills"] for s in lst if s)
    top_skills_df = pd.DataFrame(skill_counter.most_common(20), columns=["Skill", "Postings"])
    st.bar_chart(top_skills_df.set_index("Skill"), color="#10b981")

    st.markdown("---")
    st.markdown('<div class="section-header">💰 Salary Distribution (USD/yr, disclosed only)</div>', unsafe_allow_html=True)
    sal_df = df[df["annual_salary_mid_usd"].notna()].copy()
    sal_df["salary_bucket"] = pd.cut(
        sal_df["annual_salary_mid_usd"],
        bins=[0, 50000, 100000, 150000, 200000, 300000, 500000, 1000000],
        labels=["<50k","50-100k","100-150k","150-200k","200-300k","300-500k","500k+"]
    )
    sal_dist = sal_df["salary_bucket"].value_counts().sort_index().reset_index()
    sal_dist.columns = ["Range (USD/yr)", "Jobs"]
    st.bar_chart(sal_dist.set_index("Range (USD/yr)"), color="#f59e0b")

    st.markdown("""
    <div class="info-box" style="margin-top:.5rem">
      ⚠️ Only <strong>7.55%</strong> of postings disclose salary. These figures represent <em>pay-transparent</em>
      employers, not the full market. Geographic and size bias applies.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  TAB 3 — BROWSE ALL JOBS
# ═══════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">🗂️ Browse <span>All Jobs</span></div>', unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    with b1:
        search_q = st.text_input("🔍 Search job title or company", placeholder="e.g. Machine Learning Engineer")
    with b2:
        b_category = st.selectbox("Category", ["All"] + sorted(df["job_category"].unique().tolist()))
    with b3:
        b_country = st.selectbox("Country", ["All"] + sorted(df["country_name"].dropna().unique().tolist()))

    browse_df = df.copy()
    if search_q:
        q = search_q.lower()
        browse_df = browse_df[
            browse_df["job_title"].str.lower().str.contains(q, na=False) |
            browse_df["company_name"].str.lower().str.contains(q, na=False)
        ]
    if b_category != "All":
        browse_df = browse_df[browse_df["job_category"] == b_category]
    if b_country != "All":
        browse_df = browse_df[browse_df["country_name"] == b_country]

    st.markdown(f"**{len(browse_df):,} jobs found**")

    display_cols = ["job_title", "company_name", "job_category", "seniority_level",
                    "work_arrangement", "country_name", "date_posted", "annual_salary_mid_usd", "source_url"]
    show_df = browse_df[display_cols].rename(columns={
        "job_title": "Title", "company_name": "Company", "job_category": "Category",
        "seniority_level": "Seniority", "work_arrangement": "Work", "country_name": "Country",
        "date_posted": "Posted", "annual_salary_mid_usd": "Salary (USD/yr)", "source_url": "URL"
    }).head(500)

    st.dataframe(show_df, use_container_width=True, height=500)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<hr>
<div style="text-align:center; color:#334155; font-size:.8rem; padding:.8rem 0;">
  Built with <span style="color:#6366f1">Streamlit</span> + TF-IDF NLP ·
  36,250 real AI job postings · CC0 1.0 Data
</div>
""", unsafe_allow_html=True)
