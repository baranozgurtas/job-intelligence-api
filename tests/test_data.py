"""Tests for synthetic data generation."""

from src.data.generate import SKILL_TAXONOMY, generate_dataset, generate_posting


def test_generate_posting_has_required_fields():
    posting = generate_posting("ml_engineer")
    assert "title" in posting
    assert "description" in posting
    assert "role" in posting
    assert "skills" in posting
    assert posting["role"] == "ml_engineer"


def test_generate_posting_skills_count():
    posting = generate_posting("data_engineer")
    assert len(posting["skills"]) == 6


def test_generate_dataset_balanced():
    df = generate_dataset(n_per_class=50, seed=42)
    assert len(df) == 150
    assert df["role"].value_counts().to_dict() == {
        "ml_engineer": 50,
        "data_engineer": 50,
        "data_scientist": 50,
    }


def test_generate_dataset_no_nulls():
    df = generate_dataset(n_per_class=20, seed=42)
    assert df.isnull().sum().sum() == 0


def test_skill_taxonomy_all_roles_present():
    expected_roles = {"ml_engineer", "data_engineer", "data_scientist"}
    assert set(SKILL_TAXONOMY.keys()) == expected_roles
    for role in expected_roles:
        assert len(SKILL_TAXONOMY[role]) > 10
