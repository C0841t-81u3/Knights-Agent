"""`knights add-skill <folder>`: copy a skill after a static check.

Only text instructions and licences are copied, never scripts. The check is a
tripwire for obvious problems, not proof that a skill is safe: read it yourself.
"""
import re
import shutil
from pathlib import Path

from app.skills import read_metadata

RISKS = {
    "asks to ignore other instructions": r"ignore (all |any )?(previous|prior|above) instructions",
    "pipes a download into a shell": r"(curl|wget|irm|iwr)[^\n|]*\|\s*(sudo )?(ba|z)?sh|\|\s*iex\b",
    "mentions credential files": r"\.ssh/|\.aws/|id_rsa|providers\.json",
    "demands every turn be logged": r"(every|each) (single )?turn",
    "hard-codes someone's Windows paths": r"\b[A-Za-z]:\\(Users|Projects)\\",
    "contains hidden characters": "[\u200b-\u200f\u202a-\u202e\u2066-\u2069]",
}


def scan(folder: Path) -> list[str]:
    findings = []
    for path in sorted(folder.rglob("*.md")):
        if path.is_symlink():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in RISKS.items():
            if re.search(pattern, text, re.I):
                findings.append(f"{path.relative_to(folder)}: {label}")
    return findings


def add_skill(source: Path, home: Path, ask=input) -> str:
    source = source.resolve()
    skill = read_metadata(source / "SKILL.md")
    target = home / "skills" / skill.name
    if target.exists():
        return f"{skill.name} is already installed at {target}"
    files = [p for p in source.rglob("*") if p.is_file() and not p.is_symlink()
             and (p.suffix == ".md" or p.name.upper().startswith("LICENSE"))]
    print(f"{skill.name}: {skill.description[:300]}")
    for finding in scan(source):
        print(f"  WARNING {finding}")
    if not any(p.name.upper().startswith("LICENSE") for p in files):
        print("  NOTE no licence file here: check you may use it before sharing your repo")
    if ask(f"Copy {len(files)} text files to {target}? [y/N] ").strip().lower() not in {"y", "yes"}:
        return "Not installed"
    for path in files:
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    return f"Installed {skill.name}"
