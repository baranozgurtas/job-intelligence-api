"""
Streamlit UI for the Job Posting Classifier.

Provides an interactive demo interface for classifying job postings
and extracting skill tags via the FastAPI backend.
"""

import json

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_URL = "http://api:8000"  # Docker service name

st.set_page_config(
    page_title="Job Posting Classifier",
    page_icon="JC",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Role badge colors */
    .role-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.5px;
    }
    .role-ml_engineer {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .role-data_engineer {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    .role-data_scientist {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }

    /* Skill tags */
    .skill-tag {
        display: inline-block;
        padding: 4px 12px;
        margin: 3px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 500;
        border: 1.5px solid;
    }
    .skill-high {
        background: rgba(16, 185, 129, 0.1);
        border-color: #10b981;
        color: #059669;
    }
    .skill-med {
        background: rgba(245, 158, 11, 0.1);
        border-color: #f59e0b;
        color: #d97706;
    }

    /* Probability bars */
    .prob-container {
        margin: 8px 0;
    }
    .prob-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        margin-bottom: 2px;
    }
    .prob-bar-bg {
        background: #f1f5f9;
        border-radius: 8px;
        height: 28px;
        overflow: hidden;
        position: relative;
    }
    .prob-bar {
        height: 100%;
        border-radius: 8px;
        display: flex;
        align-items: center;
        padding-left: 10px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: white;
        transition: width 0.6s ease;
    }
    .prob-bar-mle { background: linear-gradient(90deg, #667eea, #764ba2); }
    .prob-bar-de { background: linear-gradient(90deg, #f093fb, #f5576c); }
    .prob-bar-ds { background: linear-gradient(90deg, #4facfe, #00f2fe); }

    /* Header */
    .header-container {
        padding: 1rem 0 2rem 0;
        border-bottom: 2px solid #e2e8f0;
        margin-bottom: 2rem;
    }
    .header-title {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem !important;
    }
    .header-sub {
        color: #64748b;
        font-size: 1rem;
    }

    /* Metric cards */
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: #1e293b;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        margin-top: 4px;
    }

    div[data-testid="stTextArea"] textarea {
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.95rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ROLE_LABELS = {
    "ml_engineer": "ML Engineer",
    "data_engineer": "Data Engineer",
    "data_scientist": "Data Scientist",
}

ROLE_EMOJIS = {
    "ml_engineer": "MLE",
    "data_engineer": "DE",
    "data_scientist": "DS",
}

BAR_CLASSES = {
    "ml_engineer": "prob-bar-mle",
    "data_engineer": "prob-bar-de",
    "data_scientist": "prob-bar-ds",
}

EXAMPLE_POSTINGS = {
    "ML Engineer": {
        "title": "Machine Learning Engineer",
        "description": (
            "We are looking for a Machine Learning Engineer to design, build, and deploy "
            "production ML systems. You will work closely with data scientists to take models "
            "from prototype to production at scale. Responsibilities include building PyTorch "
            "training pipelines, optimizing model inference with TensorRT, and managing the full "
            "ML lifecycle using MLflow. Experience with Docker, Kubernetes, and CI/CD is essential. "
            "3-5 years of experience required."
        ),
    },
    "Data Engineer": {
        "title": "Senior Data Engineer",
        "description": (
            "Join our team as a Data Engineer to architect our next-generation data platform. "
            "You'll build real-time and batch processing systems using Apache Spark and Apache Kafka, "
            "implement data transformations with dbt, and manage cloud infrastructure via Terraform. "
            "Proficiency in SQL, Airflow, and Snowflake is a must. Experience with data governance "
            "and Great Expectations for data quality. 2-5 years of experience expected."
        ),
    },
    "Data Scientist": {
        "title": "Data Scientist",
        "description": (
            "We are seeking a Data Scientist to uncover insights and drive business decisions "
            "through data. You will apply Statistical Modeling and A/B Testing to solve complex "
            "problems, build predictive models using Scikit-learn and XGBoost, and communicate "
            "findings via Tableau. Experience with NLP, Feature Engineering, and Bayesian Methods "
            "is preferred. 2-5 years of experience in a quantitative field."
        ),
    },
}


def check_api_health() -> bool:
    """Check if the API is reachable."""
    try:
        r = httpx.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200 and r.json().get("model_loaded", False)
    except Exception:
        return False


def classify_posting(title: str, description: str) -> dict | None:
    """Call the classify endpoint."""
    try:
        r = httpx.post(
            f"{API_URL}/classify",
            json={"title": title, "description": description},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def render_role_badge(role: str) -> str:
    label = ROLE_LABELS.get(role, role)
    emoji = ROLE_EMOJIS.get(role, "")
    return f'<span class="role-badge role-{role}">{emoji} {label}</span>'


def render_prob_bars(probabilities: dict) -> str:
    html = ""
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    for role, prob in sorted_probs:
        pct = prob * 100
        label = ROLE_LABELS.get(role, role)
        bar_class = BAR_CLASSES.get(role, "prob-bar-mle")
        html += f"""
        <div class="prob-container">
            <div class="prob-label">{label}</div>
            <div class="prob-bar-bg">
                <div class="prob-bar {bar_class}" style="width: {max(pct, 8)}%">
                    {pct:.1f}%
                </div>
            </div>
        </div>
        """
    return html


def render_skill_tags(skills: list) -> str:
    if not skills:
        return "<p style='color:#94a3b8;'>No skills detected</p>"
    html = ""
    for s in skills:
        css = "skill-high" if s["confidence"] >= 0.85 else "skill-med"
        html += f'<span class="skill-tag {css}">{s["skill"]}</span>'
    return html


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

# Header
st.markdown("""
<div class="header-container">
    <div class="header-title">Job Posting Classifier</div>
    <div class="header-sub">
        Classify job postings into ML Engineer · Data Engineer · Data Scientist roles
        and extract structured skill tags.
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### Quick Examples")
    st.markdown("Load a sample job posting:")

    for label, data in EXAMPLE_POSTINGS.items():
        if st.button(f"{label}", key=f"ex_{label}", use_container_width=True):
            st.session_state["title_input"] = data["title"]
            st.session_state["desc_input"] = data["description"]

    st.markdown("---")
    st.markdown("### API Status")
    healthy = check_api_health()
    if healthy:
        st.success("API Connected")
    else:
        st.error("API Unreachable")
        st.caption(f"Expected at `{API_URL}`")

    st.markdown("---")
    st.markdown("### About")
    st.caption(
        "Built with FastAPI + Scikit-learn + MLflow + Docker. Model: TF-IDF → Gradient Boosting trained on 7.3K real LinkedIn job postings."
    )

# Main content
col_input, col_spacer, col_output = st.columns([5, 0.5, 5])

with col_input:
    st.markdown("### Input")

    title = st.text_input(
        "Job Title",
        value=st.session_state.get("title_input", ""),
        placeholder="e.g. Machine Learning Engineer",
    )

    description = st.text_area(
        "Job Description",
        value=st.session_state.get("desc_input", ""),
        height=300,
        placeholder="Paste the job description here...",
    )

    classify_btn = st.button(
        "Classify",
        type="primary",
        use_container_width=True,
        disabled=not (title and description),
    )

with col_output:
    st.markdown("### Results")

    if classify_btn and title and description:
        with st.spinner("Classifying..."):
            result = classify_posting(title, description)

        if result:
            # Store result
            st.session_state["last_result"] = result

            # Role prediction
            st.markdown(render_role_badge(result["predicted_role"]), unsafe_allow_html=True)
            st.markdown("")

            # Confidence metrics
            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{result['confidence']*100:.1f}%</div>
                    <div class="metric-label">Confidence</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{len(result.get('skills', []))}</div>
                    <div class="metric-label">Skills Found</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")

            # Probability distribution
            st.markdown("**Class Probabilities**")
            st.markdown(render_prob_bars(result["probabilities"]), unsafe_allow_html=True)

            st.markdown("")

            # Skills
            st.markdown("**Extracted Skills**")
            st.markdown(render_skill_tags(result.get("skills", [])), unsafe_allow_html=True)

            # Raw JSON expander
            with st.expander("Raw API Response"):
                st.json(result)

    elif "last_result" in st.session_state:
        result = st.session_state["last_result"]
        st.markdown(render_role_badge(result["predicted_role"]), unsafe_allow_html=True)
        st.markdown("")
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{result['confidence']*100:.1f}%</div>
                <div class="metric-label">Confidence</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(result.get('skills', []))}</div>
                <div class="metric-label">Skills Found</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("")
        st.markdown("**Class Probabilities**")
        st.markdown(render_prob_bars(result["probabilities"]), unsafe_allow_html=True)
        st.markdown("")
        st.markdown("**Extracted Skills**")
        st.markdown(render_skill_tags(result.get("skills", [])), unsafe_allow_html=True)
        with st.expander("Raw API Response"):
            st.json(result)
    else:
        st.markdown(
            '<p style="color:#94a3b8; padding-top: 4rem; text-align: center;">'
            "Enter a job posting and click <strong>Classify</strong> to see results.</p>",
            unsafe_allow_html=True,
        )
