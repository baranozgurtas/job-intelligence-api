"""
Synthetic job posting generator for ML Engineer, Data Engineer, and Data Scientist roles.

Generates realistic job descriptions with controlled class balance and domain variation.
Each posting includes a title, description text, and ground-truth labels for role + skills.
"""

import json
import random
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Skill taxonomy – the canonical set of skills we extract
# ---------------------------------------------------------------------------
SKILL_TAXONOMY = {
    "ml_engineer": [
        "PyTorch",
        "TensorFlow",
        "MLflow",
        "Kubeflow",
        "Docker",
        "Kubernetes",
        "CI/CD",
        "Model Serving",
        "Feature Store",
        "Python",
        "AWS SageMaker",
        "GPU Optimization",
        "ONNX",
        "TensorRT",
        "Distributed Training",
        "Experiment Tracking",
        "Model Monitoring",
        "REST APIs",
        "gRPC",
        "Weights & Biases",
        "Ray",
        "Triton Inference Server",
    ],
    "data_engineer": [
        "Apache Spark",
        "Apache Kafka",
        "Airflow",
        "dbt",
        "SQL",
        "Python",
        "AWS Glue",
        "Snowflake",
        "BigQuery",
        "Redshift",
        "Data Modeling",
        "ETL Pipelines",
        "Data Warehousing",
        "Terraform",
        "Docker",
        "Delta Lake",
        "Apache Flink",
        "Databricks",
        "Fivetran",
        "Great Expectations",
        "Data Governance",
        "Schema Registry",
    ],
    "data_scientist": [
        "Python",
        "R",
        "SQL",
        "Pandas",
        "Scikit-learn",
        "XGBoost",
        "Statistical Modeling",
        "A/B Testing",
        "Hypothesis Testing",
        "Feature Engineering",
        "NLP",
        "Computer Vision",
        "Time Series",
        "Bayesian Methods",
        "Tableau",
        "Power BI",
        "Jupyter",
        "Causal Inference",
        "Deep Learning",
        "LLMs",
        "Hugging Face",
    ],
}

# ---------------------------------------------------------------------------
# Template components
# ---------------------------------------------------------------------------
COMPANY_TYPES = [
    "a fast-growing fintech startup",
    "a leading e-commerce platform",
    "an enterprise SaaS company",
    "a healthcare AI company",
    "a top-tier investment bank",
    "a global logistics provider",
    "a cutting-edge autonomous vehicle company",
    "a Series B climate-tech startup",
    "a Fortune 500 retail company",
    "a leading adtech platform",
    "a mid-stage biotech firm",
    "a next-gen gaming studio",
]

SENIORITY_SIGNALS = {
    "junior": ["0-2 years", "entry-level", "early career", "new graduates welcome"],
    "mid": ["2-5 years", "mid-level", "proven track record", "hands-on experience"],
    "senior": ["5+ years", "senior-level", "leadership experience", "architect-level"],
}

MLE_TEMPLATES = [
    "We are looking for a Machine Learning Engineer to design, build, and deploy production ML systems. "
    "You will work closely with data scientists to take models from prototype to production at scale. "
    "Responsibilities include building {skills_0} pipelines, optimizing model inference with {skills_1}, "
    "and managing the full ML lifecycle using {skills_2}. Experience with {skills_3} and {skills_4} is essential. "
    "You should be comfortable with {skills_5} and have {seniority} of experience in ML engineering.",
    "Join our ML Platform team to build scalable, reliable machine learning infrastructure. "
    "You'll design model training pipelines using {skills_0} and {skills_1}, deploy models via {skills_2}, "
    "and ensure production reliability with {skills_3}. We value engineers who can work with {skills_4} "
    "and have deep expertise in {skills_5}. This role requires {seniority} of relevant experience.",
    "As an ML Engineer at {company}, you will bridge the gap between research and production. "
    "Core responsibilities: building end-to-end ML pipelines with {skills_0}, serving models using {skills_1} "
    "and {skills_2}, implementing {skills_3} for continuous improvement, and containerizing workloads with {skills_4}. "
    "Strong {skills_5} skills required. {seniority} of experience preferred.",
]

DE_TEMPLATES = [
    "We're hiring a Data Engineer to build and maintain our data infrastructure at scale. "
    "You will design and implement {skills_0} pipelines, manage data workflows with {skills_1}, "
    "and ensure data quality using {skills_2}. Experience with {skills_3} and {skills_4} is required. "
    "You'll work with {skills_5} to support analytics and ML teams. {seniority} of experience expected.",
    "Join {company} as a Data Engineer to architect our next-generation data platform. "
    "You'll build real-time and batch processing systems using {skills_0} and {skills_1}, "
    "implement data transformations with {skills_2}, and manage cloud infrastructure via {skills_3}. "
    "Proficiency in {skills_4} and {skills_5} is a must. This position requires {seniority} of experience.",
    "Our Data Engineering team needs a skilled engineer to scale our data ecosystem. "
    "Daily work involves building {skills_0} workflows, optimizing {skills_1} queries, "
    "ensuring data governance with {skills_2}, and maintaining {skills_3} infrastructure. "
    "You should be proficient with {skills_4} and {skills_5}. {seniority} of data engineering experience required.",
]

DS_TEMPLATES = [
    "We are seeking a Data Scientist to uncover insights and drive business decisions through data. "
    "You will apply {skills_0} and {skills_1} to solve complex problems, build predictive models using {skills_2}, "
    "and communicate findings via {skills_3}. Experience with {skills_4} and {skills_5} is preferred. "
    "This role requires {seniority} of experience in data science or a related quantitative field.",
    "Join {company} as a Data Scientist to lead analytical initiatives across the organization. "
    "You'll design experiments using {skills_0}, build ML models with {skills_1} and {skills_2}, "
    "and present insights through {skills_3}. Proficiency in {skills_4} and hands-on {skills_5} experience "
    "are essential. {seniority} of experience in a data science role required.",
    "As a Data Scientist, you'll work on high-impact projects involving {skills_0} and {skills_1}. "
    "Responsibilities include {skills_2} for business optimization, {skills_3} for stakeholder reporting, "
    "and developing {skills_4} solutions. Strong foundation in {skills_5} is expected. "
    "{seniority} of relevant experience required. We are {company}.",
]

ROLE_TEMPLATES = {
    "ml_engineer": MLE_TEMPLATES,
    "data_engineer": DE_TEMPLATES,
    "data_scientist": DS_TEMPLATES,
}

ROLE_TITLES = {
    "ml_engineer": [
        "Machine Learning Engineer",
        "ML Engineer",
        "MLOps Engineer",
        "ML Platform Engineer",
        "Applied ML Engineer",
    ],
    "data_engineer": [
        "Data Engineer",
        "Senior Data Engineer",
        "Analytics Engineer",
        "Data Platform Engineer",
        "ETL Developer",
    ],
    "data_scientist": [
        "Data Scientist",
        "Senior Data Scientist",
        "Applied Scientist",
        "Quantitative Analyst",
        "Research Scientist - Applied",
    ],
}


def _sample_skills(role: str, n: int = 6) -> list[str]:
    """Sample n skills for a role, always including some cross-role overlap for realism."""
    primary = SKILL_TAXONOMY[role]
    # 80% from primary role, 20% overlap from other roles
    n_primary = max(1, int(n * 0.8))
    n_overlap = n - n_primary
    other_roles = [r for r in SKILL_TAXONOMY if r != role]
    overlap_pool = [s for r in other_roles for s in SKILL_TAXONOMY[r]]

    sampled = random.sample(primary, min(n_primary, len(primary)))
    sampled += random.sample(overlap_pool, min(n_overlap, len(overlap_pool)))
    random.shuffle(sampled)
    return sampled[:n]


def generate_posting(role: str) -> dict:
    """Generate a single synthetic job posting."""
    skills = _sample_skills(role, n=6)
    seniority_level = random.choice(["junior", "mid", "senior"])
    seniority = random.choice(SENIORITY_SIGNALS[seniority_level])
    company = random.choice(COMPANY_TYPES)
    template = random.choice(ROLE_TEMPLATES[role])
    title = random.choice(ROLE_TITLES[role])

    description = template.format(
        skills_0=skills[0],
        skills_1=skills[1],
        skills_2=skills[2],
        skills_3=skills[3],
        skills_4=skills[4],
        skills_5=skills[5],
        seniority=seniority,
        company=company,
    )

    return {
        "title": title,
        "description": description,
        "role": role,
        "skills": skills,
        "seniority": seniority_level,
    }


def generate_dataset(n_per_class: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced dataset of synthetic job postings."""
    random.seed(seed)
    records = []
    for role in ["ml_engineer", "data_engineer", "data_scientist"]:
        for _ in range(n_per_class):
            records.append(generate_posting(role))
    df = pd.DataFrame(records)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    output_dir = Path(__file__).resolve().parent.parent.parent / "data"
    output_dir.mkdir(exist_ok=True)

    df = generate_dataset(n_per_class=500, seed=42)
    df.to_csv(output_dir / "job_postings.csv", index=False)
    df.to_json(output_dir / "job_postings.jsonl", orient="records", lines=True)

    # Save skill taxonomy as reference
    with open(output_dir / "skill_taxonomy.json", "w") as f:
        json.dump(SKILL_TAXONOMY, f, indent=2)

    print(f"Generated {len(df)} job postings")
    print(f"Class distribution:\n{df['role'].value_counts()}")
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
