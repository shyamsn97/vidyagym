import ast
from pathlib import Path

import grimp


def test_package_initializers_only_export_names():
    root = Path(__file__).parents[1] / "vidyagym"
    allowed_assignments = {"__all__", "__version__"}
    violations = []
    for path in root.rglob("__init__.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for index, node in enumerate(tree.body):
            if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {target.id for target in targets if isinstance(target, ast.Name)}
                if names and names <= allowed_assignments:
                    continue
            violations.append(f"{path.relative_to(root.parent)}:{node.lineno} {type(node).__name__}")
    assert not violations, "__init__.py files may only import and export:\n" + "\n".join(violations)


def test_first_party_import_graph_is_acyclic():
    graph = grimp.build_graph(
        "vidyagym", include_external_packages=False, cache_dir=None
    )
    breakers = sorted(graph.nominate_cycle_breakers("vidyagym"))
    assert not breakers, f"first-party import cycles need these edges removed: {breakers}"

