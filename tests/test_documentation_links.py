import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)")
SCRIPT_PATH_RE = re.compile(r"(?<![\w./-])(scripts/[\w./-]+\.(?:py|sh))(?![\w./-])")


def _release_markdown_files() -> list[Path]:
    files = [
        path
        for path in (
            ROOT / "README.md",
            ROOT / "REPRODUCIBILITY.md",
            ROOT / "CONTRIBUTING.md",
        )
        if path.is_file()
    ]
    for directory in (ROOT / "docs", ROOT / "data", ROOT / "baseline"):
        if directory.is_dir():
            files.extend(sorted(directory.rglob("*.md")))
    return files


def test_release_markdown_local_links_exist() -> None:
    missing: list[str] = []
    for document in _release_markdown_files():
        content = document.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK_RE.findall(content):
            if raw_target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            relative_target = unquote(raw_target.split("#", 1)[0].split("?", 1)[0])
            if not relative_target:
                continue
            target = (document.parent / relative_target).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                missing.append(f"{document.relative_to(ROOT)} -> {raw_target}")
    assert not missing, "Missing local Markdown links:\n" + "\n".join(missing)


def test_documented_script_paths_exist() -> None:
    missing: list[str] = []
    for document in _release_markdown_files():
        content = document.read_text(encoding="utf-8")
        for relative_path in SCRIPT_PATH_RE.findall(content):
            if not (ROOT / relative_path).is_file():
                missing.append(f"{document.relative_to(ROOT)} -> {relative_path}")
    assert not missing, "Missing documented scripts:\n" + "\n".join(missing)
