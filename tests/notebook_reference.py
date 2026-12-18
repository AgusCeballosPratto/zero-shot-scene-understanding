"""Extract reference implementations straight from the graded notebook.

Equivalence tests compare every migrated function against the *original* code in
``notebooks/TPI_IA_2026P_23.ipynb``, so any accidental change during the refactor is caught.
Only the requested top-level definitions are executed (never whole cells), so nothing touches
Kaggle paths, models or ground truth. As in a notebook, a later definition overrides an earlier
one with the same name.
"""

from __future__ import annotations

import ast
import json
from functools import lru_cache
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "TPI_IA_2026P_23.ipynb"


@lru_cache(maxsize=1)
def _definitions() -> dict[str, str]:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    defs: dict[str, str] = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        # IPython magics / shell escapes are not Python.
        source = "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in lines)
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        src_lines = source.split("\n")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                # Include decorators (@contextmanager, @torch.no_grad(), ...), which
                # ast.get_source_segment leaves out.
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                defs[node.name] = "\n".join(src_lines[start - 1:node.end_lineno])
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        defs[t.id] = ast.get_source_segment(source, node)
    return defs


def load_reference(*names: str, namespace: dict | None = None) -> dict:
    """Execute the notebook's definitions of ``names`` (in the given order) and return the
    namespace. ``namespace`` provides the globals they need (imports, CONFIG, VOCAB, ...)."""
    ns = dict(namespace or {})
    defs = _definitions()
    for name in names:
        if name not in defs:
            raise KeyError(f"{name!r} is not defined at top level in the notebook")
        exec(compile(defs[name], f"<notebook:{name}>", "exec"), ns)  # noqa: S102
    return ns
