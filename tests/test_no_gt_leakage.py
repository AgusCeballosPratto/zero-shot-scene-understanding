"""Rule #1 of the project, enforced statically: the inference pipeline never reads ground truth.

Every module under ``scene_understanding`` except ``scene_understanding.evaluation`` must not
import the evaluation package nor mention the annotation-only fields.
"""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "src" / "scene_understanding"
FORBIDDEN_STRINGS = ("annotations.json", "neg_category_ids", "not_exhaustive_category_ids")
# cli.py hosts both inference commands and the `evaluate` command (which legitimately reads GT),
# so it is checked per function below instead of per module.
PIPELINE_MODULES = sorted(p for p in PKG.rglob("*.py")
                          if "evaluation" not in p.relative_to(PKG).parts and p.name != "cli.py")


@pytest.mark.parametrize("path", PIPELINE_MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_pipeline_module_does_not_touch_ground_truth(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("scene_understanding.evaluation"), node.module
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("scene_understanding.evaluation"), alias.name
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for s in FORBIDDEN_STRINGS:
                # Docstrings may explain the rule; only flag non-docstring literals.
                if s in node.value and not _is_docstring(tree, node):
                    pytest.fail(f"{path.name}: references {s!r}")


def _is_docstring(tree, const):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and body[0].value is const:
                return True
    return False


INFERENCE_COMMANDS = ["make_submission", "cmd_predict", "cmd_ask", "cmd_submit", "cmd_validate"]


@pytest.mark.parametrize("func", INFERENCE_COMMANDS)
def test_cli_inference_commands_do_not_touch_ground_truth(func):
    tree = ast.parse((PKG / "cli.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func)
    src = ast.unparse(node)
    assert "scene_understanding.evaluation" not in src
    assert not [s for s in FORBIDDEN_STRINGS if s in src]


def test_cli_evaluate_is_the_only_command_importing_evaluation():
    tree = ast.parse((PKG / "cli.py").read_text(encoding="utf-8"))
    users = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)
             and "scene_understanding.evaluation" in ast.unparse(n)}
    assert users == {"cmd_evaluate"}
