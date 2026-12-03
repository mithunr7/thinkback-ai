"""Unit and security tests for the custom recursive-descent mathematical parser."""

from pathlib import Path
import sympy as sp

from src.parser import extract_math_candidate, parse_math_step, parse_to_sympy


def test_parses_linear_equation_and_implicit_multiplication():
    step = parse_math_step("2x + 5 = 11", step_number=1)
    assert step.parse_status == "parsed"
    assert step.step_kind == "equation"
    assert step.variables == ["x"]

    obj_paren, err, status = parse_to_sympy("2(x + 3)")
    assert status == "parsed" and err is None
    assert sp.simplify(obj_paren - sp.Symbol("x", real=True) * 2 - 6) == 0

    obj_double_paren, err, status = parse_to_sympy("(x + 2)(x - 3)")
    assert status == "parsed" and err is None
    x = sp.Symbol("x", real=True)
    assert sp.simplify(obj_double_paren - (x**2 - x - 6)) == 0

    obj_trailing_num, err, status = parse_to_sympy("(x + 1)2")
    assert status == "parsed" and err is None
    assert sp.simplify(obj_trailing_num - (2 * x + 2)) == 0


def test_parses_brackets_fractions_decimals_and_signs():
    obj_frac, _, status = parse_to_sympy("x/2 + 3/4 = 5")
    assert status == "parsed"
    assert isinstance(obj_frac, sp.Eq)

    obj_dec, _, status_dec = parse_to_sympy("0.5x - 1.25 = 2.75")
    assert status_dec == "parsed"
    assert isinstance(obj_dec, sp.Eq)

    obj_sign, _, status_sign = parse_to_sympy("-x^2 + (-x)^2")
    assert status_sign == "parsed"
    assert obj_sign == 0

    step_unicode = parse_math_step("(a + b)² − 2ab", step_number=1)
    assert step_unicode.parse_status == "parsed"
    assert step_unicode.step_kind == "expression"
    assert step_unicode.variables == ["a", "b"]


def test_rejects_code_injection_function_calls_and_attribute_access():
    malicious_inputs = [
        "__import__('os')",
        "__import__('os').system('dir')",
        "x.__class__",
        "x.__class__.__base__",
        "x.imag",
        "(1).real",
        "open('file')",
        "eval('2+2')",
        "exec('x=1')",
        "print(x)",
        "sin(x)",
        "getattr(x, 'y')",
        "lambda x: x + 1",
        "[x for x in range(10)]",
    ]
    for bad in malicious_inputs:
        obj, err, status = parse_to_sympy(bad)
        assert obj is None
        assert status in ("unsafe_rejected", "syntax_error"), f"Failed to reject {bad}"
        assert err is not None


def test_rejects_malformed_expressions_large_powers_and_excessive_nesting():
    malformed = [
        "",
        "   ",
        "2x = = 4",
        "2x = 6 = 3",
        "2 + * 3",
        "2x + )",
        "(2x + 1",
        "()",
        "1/0",
        "1/(2 - 2)",
        "2 3",
        "1.2.3",
        "5.",
        ".5",
        "2//3",
    ]
    for bad in malformed:
        _, err, status = parse_to_sympy(bad)
        assert status in ("syntax_error", "unsafe_rejected"), f"Failed on malformed: {bad!r}"
        assert err is not None

    # Extremely large powers
    for huge_pow in ("x^999999", "2^1000", "x**100", "x^(-50)"):
        _, err, status = parse_to_sympy(huge_pow)
        assert status == "unsafe_rejected", f"Failed to reject huge power: {huge_pow}"
        assert err is not None

    # Chained or non-integer exponents
    for bad_pow in ("2^x", "x^2^3", "x^(1/2)"):
        _, err, status = parse_to_sympy(bad_pow)
        assert status in ("unsupported", "syntax_error"), f"Failed on {bad_pow}"
        assert err is not None

    # Excessive parenthesis nesting
    deeply_nested = "(" * 25 + "x" + ")" * 25
    _, err, status = parse_to_sympy(deeply_nested)
    assert status == "unsafe_rejected"
    assert err is not None


def test_rejects_multivar_equations_as_unsupported():
    _, _, status_two_var = parse_to_sympy("2x + 3y = 12")
    assert status_two_var == "unsupported"


def test_constant_vs_variable_denominators():
    # Constant nonzero denominators are supported
    s1 = parse_math_step("x/2", step_number=1)
    assert s1.parse_status == "parsed"

    s2 = parse_math_step("(2x+4)/3", step_number=2)
    assert s2.parse_status == "parsed"

    # Variable denominators must be rejected as unsupported before SymPy simplification
    for expr in ("x/(x+1)", "(x^2-1)/(x-1)", "x/(x - x + 2)", "(x - 1)^(-1)"):
        obj, err, status = parse_to_sympy(expr)
        assert obj is None
        assert status == "unsupported", f"Expected unsupported for {expr}, got {status}"
        assert err is not None


def test_extracts_math_candidate_from_natural_language():
    assert extract_math_candidate("Oh I think it should be 2x - 6 + 4 = 12?") == "2x - 6 + 4 = 12"
    assert extract_math_candidate("Wait, why does -3 change?") is None
    assert extract_math_candidate("I am totally lost on this step") is None


def test_no_prohibited_parsing_functions_in_parser_source():
    import ast

    prohibited = {"parse_expr", "stringify_expr", "sympify", "eval", "exec"}
    for py_file in Path("src").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name not in prohibited, f"Prohibited import {alias.name} in {py_file}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in prohibited, f"Prohibited call {node.func.id} in {py_file}"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in prohibited, f"Prohibited method call {node.func.attr} in {py_file}"
