"""Deterministic resume fact & job description skill extraction (no external LLM)."""

from __future__ import annotations

import re
from typing import Any

_KNOWN_TECH = (
    "Python", "TypeScript", "JavaScript", "Rust", "Java", "C++", "C#", "Go",
    "React", "Next.js", "FastAPI", "Django", "Flask", "Node.js", "Express", "Tauri",
    "PostgreSQL", "MongoDB", "MySQL", "SQLite", "Redis", "Docker", "Kubernetes",
    "AWS", "GCP", "Azure", "REST", "WebSocket", "GraphQL", "JWT", "OAuth",
    "ONNX", "PyTorch", "TensorFlow", "Scikit-learn", "Git", "Linux",
)

_SECTION_MAP = {
    "education": ("education", "academic"),
    "skill": ("skills", "technical"),
    "technolog": ("skills", "technical"),
    "project": ("projects", "project"),
    "experience": ("experience", "work"),
    "internship": ("experience", "internship"),
    "employment": ("experience", "work"),
    "certification": ("certifications", "certification"),
    "achievement": ("achievements", "achievement"),
    "award": ("achievements", "achievement"),
}


def parse_resume_facts(text: str, source_name: str = "resume") -> dict[str, Any]:
    """Extract structured resume sections & facts retaining exact source line references."""
    facts: list[dict[str, Any]] = []
    current_cat = "general"
    technologies: list[str] = []
    seen_tech: set[str] = set()

    for tech in _KNOWN_TECH:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(tech)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            if tech not in seen_tech:
                seen_tech.add(tech)
                technologies.append(tech)

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        low = line.lower().rstrip(":")
        matched_section = False
        if len(line) <= 50:
            for key, (cat, _) in _SECTION_MAP.items():
                if key in low:
                    current_cat = cat
                    matched_section = True
                    break
        if matched_section:
            continue

        clean_line = line.lstrip("•-* ").strip()
        if len(clean_line) < 6:
            continue
        needs_review = current_cat == "general"
        facts.append(
            {
                "category": current_cat,
                "fact_text": clean_line,
                "source_ref": f"{source_name}:L{line_no}",
                "claim_origin": "verified_personal_fact",
                "needs_review": needs_review,
            }
        )

    return {
        "facts": facts,
        "technologies": technologies,
        "needs_review_count": sum(1 for f in facts if f["needs_review"]),
    }


def extract_jd_context(text: str, company: str = "", role: str = "") -> dict[str, Any]:
    """Deterministically extract required/preferred skills and focus areas from JD text."""
    required: list[str] = []
    preferred: list[str] = []
    responsibilities: list[str] = []
    mode = "general"

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if "prefer" in low or "nice to have" in low or "bonus" in low:
            mode = "preferred"
        elif "requir" in low or "must have" in low or "qualification" in low:
            mode = "required"
        elif "responsib" in low or "what you'll do" in low:
            mode = "responsibilities"
        elif mode == "responsibilities" and len(s) > 10:
            responsibilities.append(s.lstrip("•-* ").strip())

    for tech in _KNOWN_TECH:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(tech)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            if mode == "preferred" and tech.lower() not in text.lower().split("prefer")[0]:
                preferred.append(tech)
            else:
                required.append(tech)

    return {
        "company": company,
        "role": role,
        "required_skills": sorted(set(required)),
        "preferred_skills": sorted(set(preferred)),
        "responsibilities": responsibilities[:15],
    }
