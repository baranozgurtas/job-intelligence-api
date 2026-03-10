"""Tests for skill extraction."""

import json
from pathlib import Path

import pytest

from src.data.generate import SKILL_TAXONOMY


@pytest.fixture
def taxonomy_path(tmp_path):
    path = tmp_path / "taxonomy.json"
    path.write_text(json.dumps(SKILL_TAXONOMY))
    return path


@pytest.fixture
def extractor(taxonomy_path):
    from src.models.skill_extractor import SkillExtractor
    return SkillExtractor(taxonomy_path)


def test_extract_pytorch(extractor):
    text = "We need someone with PyTorch and TensorFlow experience."
    skills = extractor.extract_as_tags(text)
    assert "PyTorch" in skills
    assert "TensorFlow" in skills


def test_extract_returns_confidence(extractor):
    text = "Strong SQL and Python skills required. Must know SQL deeply."
    results = extractor.extract(text)
    sql_result = next(r for r in results if r.skill == "SQL")
    assert sql_result.confidence > 0.8


def test_extract_empty_text(extractor):
    results = extractor.extract("")
    assert results == []


def test_extract_no_skills(extractor):
    text = "We are looking for a talented individual to join our team."
    results = extractor.extract(text)
    assert results == []


def test_case_insensitive(extractor):
    text = "Must know PYTHON and docker"
    skills = extractor.extract_as_tags(text)
    assert "Python" in skills
    assert "Docker" in skills


def test_primary_roles_populated(extractor):
    text = "Experience with Apache Spark required."
    results = extractor.extract(text)
    spark = next(r for r in results if r.skill == "Apache Spark")
    assert "data_engineer" in spark.primary_roles
