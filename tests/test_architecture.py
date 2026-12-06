"""The frontend and the notebook must reach the ML service only through REST."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"api", "sklearn", "lightgbm", "tensorflow", "keras", "joblib", "xgboost"}


def imported_modules(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return mods


def test_streamlit_app_has_no_ml_imports():
    files = list((ROOT / "streamlit_app").rglob("*.py"))
    assert len(files) >= 7
    for f in files:
        bad = imported_modules(f.read_text()) & FORBIDDEN
        assert not bad, f"{f.relative_to(ROOT)} imports {bad}"


def test_notebook_has_no_ml_imports():
    nb = json.loads((ROOT / "notebooks" / "client_demo.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert not (imported_modules(code) & FORBIDDEN)
