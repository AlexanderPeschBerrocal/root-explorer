"""Restricted, NumPy-vectorised mathematical expressions for histogram fits.

Only AST nodes explicitly accepted by the validator are ever interpreted.
User-provided source is never compiled or executed as Python.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable

import numpy as np

MAX_EXPRESSION_LENGTH = 512
MAX_EXPRESSION_NODES = 128
MAX_EXPRESSION_DEPTH = 24
MAX_FIT_PARAMETERS = 12
FIT_FUNCTION_NAMES = ("exp", "log", "sqrt", "abs", "sin", "cos", "tan", "sinh", "cosh", "tanh")


def _fit_functions() -> dict[str, np.ufunc]:
    """Keep the whitelist explicit and reconstructible in standalone exports."""
    return {
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "tanh": np.tanh,
    }


def _refuse_root_function(name: str) -> None:
    """Explain names of ROOT's predefined functions, which would become parameters."""
    models = {
        "gaus": "Gaussian",
        "gausn": "Gaussian",
        "expo": "Exponential",
        "crystalball": "Crystal Ball",
        "crystalballn": "Crystal Ball",
    }
    examples = {
        "pol": "a + b * x",
        "cheb": "a + b * x",
        "chebyshev": "a + b * x",
        "breitwigner": "A / ((x - m)**2 + (g / 2)**2)",
    }
    if name in models:
        raise ValueError(
            f"The ROOT function {name!r} is not available here. "
            f"Choose the fit model {models[name]!r} instead."
        )
    if name in ("landau", "landaun"):
        raise ValueError(f"The ROOT function {name!r} is not available here.")
    match = re.fullmatch(r"(?:(pol|cheb|chebyshev)\d+|(breitwigner))", name)
    if match:
        raise ValueError(
            f"The ROOT function {name!r} is not available here. "
            f"Write it as a formula, for example {examples[match[1] or match[2]]}."
        )


def _check_expression_node(node: ast.AST, parameters: list[str], depth: int = 0) -> None:
    if depth > MAX_EXPRESSION_DEPTH:
        raise ValueError("Expression nesting is too deep.")
    if isinstance(node, ast.Expression):
        _check_expression_node(node.body, parameters, depth + 1)
    elif isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Only finite numeric literals are allowed.")
        if abs(value) > 1e100 or not np.isfinite(float(value)):
            raise ValueError("Numeric literal is too large or non-finite.")
    elif isinstance(node, ast.Name):
        _refuse_root_function(node.id)
        if node.id.startswith("_"):
            raise ValueError("Identifiers beginning with '_' are not allowed.")
        if node.id in FIT_FUNCTION_NAMES:
            raise ValueError(f"Function {node.id!r} must be called with one argument.")
        if node.id not in ("x", "pi", "e") and node.id not in parameters:
            parameters.append(node.id)
            if len(parameters) > MAX_FIT_PARAMETERS:
                raise ValueError(f"At most {MAX_FIT_PARAMETERS} fit parameters are supported.")
    elif isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            exponent = node.right.value
            if isinstance(exponent, (int, float)) and abs(exponent) > 64:
                raise ValueError("Literal exponents above 64 are not supported.")
        _check_expression_node(node.left, parameters, depth + 1)
        _check_expression_node(node.right, parameters, depth + 1)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        raise ValueError("Use ** instead of ^ for powers, for example x**2.")
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _check_expression_node(node.operand, parameters, depth + 1)
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            _refuse_root_function(node.func.id)
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in FIT_FUNCTION_NAMES
            or len(node.args) != 1
            or node.keywords
        ):
            raise ValueError(
                "Only whitelisted mathematical functions with one argument are allowed."
            )
        _check_expression_node(node.args[0], parameters, depth + 1)
    else:
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}.")


def _parsed_expression(expression: str) -> tuple[ast.Expression, tuple[str, ...]]:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Enter a non-empty mathematical expression.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds {MAX_EXPRESSION_LENGTH} characters.")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid mathematical expression syntax.") from exc
    if len(list(ast.walk(tree))) > MAX_EXPRESSION_NODES:
        raise ValueError("Expression is too complex.")
    parameters: list[str] = []
    _check_expression_node(tree, parameters)
    if not parameters:
        raise ValueError("Expression must contain at least one fit parameter besides x.")
    return tree, tuple(parameters)


def discover_fit_parameters(expression: str) -> tuple[str, ...]:
    """Return first-occurrence-order free parameters from a validated expression."""
    return _parsed_expression(expression)[1]


def expression_contains_x(expression: str) -> bool:
    """Return whether a validated expression depends on x at all."""
    tree = _parsed_expression(expression)[0]
    return any(isinstance(node, ast.Name) and node.id == "x" for node in ast.walk(tree))


def _polynomial_degree(node: ast.AST, names: set[str]) -> int:
    """Return the degree in ``names``: 0, 1 (linear) or 2 for anything else."""
    if isinstance(node, ast.Expression):
        return _polynomial_degree(node.body, names)
    if isinstance(node, ast.Name):
        return int(node.id in names)
    if isinstance(node, ast.UnaryOp):
        return _polynomial_degree(node.operand, names)
    if isinstance(node, ast.Call):
        return 2 * min(_polynomial_degree(node.args[0], names), 1)
    if isinstance(node, ast.BinOp):
        left = _polynomial_degree(node.left, names)
        right = _polynomial_degree(node.right, names)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return max(left, right)
        if isinstance(node.op, ast.Mult):
            return min(left + right, 2)
        if isinstance(node.op, ast.Div) and right == 0:
            return left
        return 2 * min(left + right, 1)
    return 0


def expression_parameter_roles(expression: str) -> dict[str, str]:
    """Describe how each parameter enters, to choose its initial value from the data.

    ``linear`` parameters scale or shift the model and can be calculated once the
    others are known. The others are named by their relation to ``x``: ``position``
    (``x - p``), ``negated position`` (``x + p``), ``width`` (``x / p`` or added to a
    power of ``x``), ``rate`` (``x * p``) or ``other``. This is a heuristic: in unusual
    forms, the role can differ from the meaning of the parameter.
    """
    tree, names = _parsed_expression(expression)
    linear: set[str] = set()
    for name in names:
        if _polynomial_degree(tree, linear | {name}) <= 1:
            linear.add(name)
    roles = dict.fromkeys(names, "other")
    roles.update(dict.fromkeys(linear, "linear"))

    def is_negated(node: ast.BinOp, name: str) -> bool:
        """Return whether x and the parameter change the sum in the same direction."""

        def value(x: float, p: float) -> float:
            parameters = {**dict.fromkeys(names, 1.0), name: p}
            with np.errstate(all="ignore"):
                return float(_evaluate_expression_node(node, np.asarray(x), parameters))

        return (value(1, 0) - value(0, 0)) * (value(0, 1) - value(0, 0)) > 0

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):  # The innermost relation decides.
            visit(child)
        if not isinstance(node, ast.BinOp):
            return
        for side, other in ((node.left, node.right), (node.right, node.left)):
            degree = _polynomial_degree(side, {"x"})
            if degree == 0:
                continue
            if isinstance(node.op, (ast.Add, ast.Sub)):
                role = "position" if degree == 1 else "width"
                if degree == 1 and _polynomial_degree(side, set(names)) > 0:
                    continue  # A phase or exponent, as in sin(k * x + p).
            elif isinstance(node.op, ast.Mult):
                role = "rate"
            elif isinstance(node.op, ast.Div) and side is node.left:
                role = "width"
            else:
                continue
            for item in ast.walk(other):
                if isinstance(item, ast.Name) and roles.get(item.id) == "other":
                    negated = role == "position" and is_negated(node, item.id)
                    roles[item.id] = "negated position" if negated else role

    visit(tree)
    return roles


def _evaluate_expression_node(
    node: ast.AST, x: np.ndarray, parameters: dict[str, float]
) -> np.ndarray | float:
    if isinstance(node, ast.Expression):
        return _evaluate_expression_node(node.body, x, parameters)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x
        if node.id == "pi":
            return np.pi
        if node.id == "e":
            return np.e
        return parameters[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_expression_node(node.operand, x, parameters)
        return +operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp):
        left = _evaluate_expression_node(node.left, x, parameters)
        right = _evaluate_expression_node(node.right, x, parameters)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return np.divide(left, right)
        if isinstance(node.op, ast.Pow):
            return np.power(left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        argument = _evaluate_expression_node(node.args[0], x, parameters)
        result: np.ndarray | float = _fit_functions()[node.func.id](argument)
        return result
    # This should be unreachable: _parsed_expression validated every node.
    raise ValueError("Unsupported expression node.")


def fit_expression_evaluator(
    expression: str, x: np.ndarray
) -> Callable[[dict[str, float]], np.ndarray]:
    """Validate the expression once and return its values at ``x`` for given parameters."""
    tree, names = _parsed_expression(expression)
    coordinates = np.asarray(x, dtype=float)

    def evaluate(parameters: dict[str, float]) -> np.ndarray:
        if set(parameters) != set(names):
            raise ValueError("Expression parameters do not match the supplied fit parameters.")
        with np.errstate(all="ignore"):
            values = np.asarray(
                _evaluate_expression_node(tree, coordinates, parameters), dtype=float
            )
        return np.broadcast_to(values, coordinates.shape)

    return evaluate


def evaluate_fit_expression(
    expression: str, x: np.ndarray, parameters: dict[str, float]
) -> np.ndarray:
    """Evaluate only validated arithmetic and whitelisted functions on NumPy arrays."""
    return fit_expression_evaluator(expression, x)(parameters)
