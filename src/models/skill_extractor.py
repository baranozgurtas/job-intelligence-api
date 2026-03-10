"""
Skill extractor: extracts structured skill tags from job posting text.

Uses a taxonomy-based approach with fuzzy matching to identify skills
mentioned in job descriptions. Returns normalized skill names with
confidence scores and role-relevance mapping.
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel

# Default taxonomy path
DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "skill_taxonomy.json"


class ExtractedSkill(BaseModel):
    skill: str
    confidence: float
    primary_roles: list[str]


class SkillExtractor:
    """Extracts skills from job posting text using taxonomy-based matching."""

    def __init__(self, taxonomy_path: str | Path | None = None):
        taxonomy_path = Path(taxonomy_path) if taxonomy_path else DEFAULT_TAXONOMY_PATH
        with open(taxonomy_path) as f:
            self.taxonomy: dict[str, list[str]] = json.load(f)

        # Build reverse index: skill -> list of roles
        self.skill_to_roles: dict[str, list[str]] = {}
        self.skill_patterns: dict[str, re.Pattern] = {}

        for role, skills in self.taxonomy.items():
            for skill in skills:
                self.skill_to_roles.setdefault(skill, []).append(role)
                # Create case-insensitive regex pattern with word boundaries
                escaped = re.escape(skill)
                self.skill_patterns[skill] = re.compile(
                    rf"\b{escaped}\b", re.IGNORECASE
                )

    def extract(self, text: str) -> list[ExtractedSkill]:
        """Extract skills from text with confidence scores."""
        results = []
        text_lower = text.lower()

        for skill, pattern in self.skill_patterns.items():
            matches = pattern.findall(text)
            if matches:
                # Confidence based on: exact match (1.0), frequency boost
                count = len(matches)
                confidence = min(1.0, 0.8 + (count - 1) * 0.1)

                results.append(
                    ExtractedSkill(
                        skill=skill,
                        confidence=round(confidence, 2),
                        primary_roles=self.skill_to_roles[skill],
                    )
                )

        # Sort by confidence descending
        results.sort(key=lambda x: x.confidence, reverse=True)
        return results

    def extract_as_tags(self, text: str) -> list[str]:
        """Simple extraction returning just skill names."""
        return [s.skill for s in self.extract(text)]
