"""
Data preprocessing pipeline for real LinkedIn job postings.

Loads raw Kaggle data (job_postings.csv + job_skills.csv), assigns role labels
based on job title keywords, merges with skills, and produces a clean dataset
ready for model training.

Source: https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills
"""

import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------------------
# Role classification keywords (applied to job titles)
# ---------------------------------------------------------------------------
MLE_KEYWORDS = [
    "machine learning",
    "ml engineer",
    "mlops",
    "mls engineer",
    "ml accelerator",
    "deep learning",
    "ai engineer",
    "artificial intelligence engineer",
    "nlp engineer",
    "computer vision engineer",
]
DE_KEYWORDS = [
    "data engineer",
    "etl",
    "data warehouse",
    "data pipeline",
    "data platform",
    "data architect",
    "database admin",
    "database developer",
    "data modeling",
    "data modeler",
    "data infrastructure",
    "dbt developer",
    "data manager",
    "data steward",
    "master data",
    "data governance",
    "data management",
    "data integration",
]
DS_KEYWORDS = [
    "data scientist",
    "data analyst",
    "data analysis",
    "research scientist",
    "quantitative",
    "analytics engineer",
    "business intelligence",
    "bi analyst",
    "bi developer",
    "data science manager",
    "analytics manager",
    "insight analyst",
]


def classify_title(title: str) -> str | None:
    """Classify a job title into one of three roles based on keyword matching."""
    t = title.lower()
    if any(k in t for k in MLE_KEYWORDS):
        return "ml_engineer"
    if any(k in t for k in DE_KEYWORDS):
        return "data_engineer"
    if any(k in t for k in DS_KEYWORDS):
        return "data_scientist"
    return None


def load_and_preprocess(raw_dir: Path | None = None) -> pd.DataFrame:
    """
    Load raw CSVs, assign labels, merge, and return clean dataset.

    Returns DataFrame with columns: job_title, job_skills, role, text
    """
    raw_dir = raw_dir or PROJECT_ROOT / "data" / "raw"

    # Load raw data
    postings_path = raw_dir / "job_postings.csv"
    skills_path = raw_dir / "job_skills.csv"

    if not postings_path.exists() or not skills_path.exists():
        raise FileNotFoundError(
            f"Raw data not found in {raw_dir}. "
            "Download from: https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills"
        )

    logger.info(f"Loading data from {raw_dir}")
    postings = pd.read_csv(postings_path)
    skills = pd.read_csv(skills_path)

    logger.info(f"Raw postings: {len(postings)}, Raw skills: {len(skills)}")

    # Assign role labels from job titles
    postings["role"] = postings["job_title"].apply(classify_title)

    # Log mapping stats
    mapped = postings["role"].notna().sum()
    logger.info(f"Title mapping: {mapped}/{len(postings)} ({mapped / len(postings) * 100:.1f}%) mapped to roles")

    # Filter to mapped rows and merge with skills
    labeled = postings[postings["role"].notna()].copy()
    merged = labeled.merge(skills, on="job_link", how="inner")
    merged = merged.dropna(subset=["job_skills"])

    # Create text feature: title + skills
    merged["text"] = merged["job_title"] + " | " + merged["job_skills"]

    # Select final columns
    df = merged[["job_title", "job_skills", "role", "job_level", "text"]].copy()
    df = df.reset_index(drop=True)

    logger.info(f"Final dataset: {len(df)} samples")
    logger.info(f"Class distribution:\n{df['role'].value_counts().to_string()}")

    return df


def build_skill_taxonomy(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Build a skill taxonomy from real data: for each role, find the most
    common skills across all postings.
    """
    taxonomy = {}
    for role in ["ml_engineer", "data_engineer", "data_scientist"]:
        role_df = df[df["role"] == role]
        # Flatten all skills
        all_skills = []
        for skills_str in role_df["job_skills"]:
            all_skills.extend([s.strip() for s in skills_str.split(",")])
        # Count and take top 30
        skill_counts = pd.Series(all_skills).value_counts()
        taxonomy[role] = skill_counts.head(30).index.tolist()

    return taxonomy


def main():
    output_dir = PROJECT_ROOT / "data"
    output_dir.mkdir(exist_ok=True)

    # Preprocess
    df = load_and_preprocess()

    # Save processed dataset
    df.to_csv(output_dir / "job_postings.csv", index=False)
    logger.info(f"Saved processed data to {output_dir / 'job_postings.csv'}")

    # Build and save skill taxonomy from real data
    taxonomy = build_skill_taxonomy(df)
    with open(output_dir / "skill_taxonomy.json", "w") as f:
        json.dump(taxonomy, f, indent=2)
    logger.info(f"Saved skill taxonomy to {output_dir / 'skill_taxonomy.json'}")

    # Print summary
    print(f"\nDataset ready: {len(df)} samples")
    print(f"Class distribution:\n{df['role'].value_counts()}")
    print("\nSkill taxonomy built from real data:")
    for role, skills in taxonomy.items():
        print(f"  {role}: {len(skills)} skills (top 5: {', '.join(skills[:5])})")


if __name__ == "__main__":
    main()
