import ast
import math
import operator
import re


_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
_FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "log2": math.log2, "exp": math.exp, "abs": abs}


def evaluate(expression: str) -> float:
    """Evaluate one bounded numeric expression without evaluating Python code."""
    if len(expression) > 200:
        raise ValueError("Calculation is too long")
    tree = ast.parse(expression.strip().replace("^", "**"), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 70:
        raise ValueError("Calculation is too complex")

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            result = float(node.value)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            result = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 32:
                raise ValueError("Exponent is out of range")
            result = _OPERATORS[type(node.op)](left, right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords:
            result = _FUNCTIONS[node.func.id](visit(node.args[0]))
        else:
            raise ValueError("Unsupported calculation")
        if not isinstance(result, (int, float)) or not math.isfinite(result) or abs(result) > 1e100:
            raise ValueError("Result is out of range")
        return result

    return visit(tree.body)


def explicit_expression(query: str) -> str:
    match = re.search(r"(?:calculate|compute|evaluate|what is)\s+([\d.()^+*/\-\s]+)[?!.]*\s*$", query, re.IGNORECASE)
    expression = match[1].strip().rstrip(".") if match else ""
    return expression if re.search(r"[+*/^-]", expression) else ""
