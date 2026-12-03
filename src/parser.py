"""Custom restricted recursive-descent mathematical parser.

Tokenizes plain-text algebra and constructs SymPy expressions exclusively via
approved SymPy constructors (Integer, Rational, Symbol, Add, Mul, Pow, Eq).
Never calls eval(), exec(), sympify(), or SymPy's parse_expr().
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Optional, Tuple, Union

import sympy as sp

from src.schemas import ParsedStep

_ALLOWED_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALLOWED_SYMBOLS: dict[str, sp.Symbol] = {
    ch: sp.Symbol(ch, real=True) for ch in _ALLOWED_LETTERS
}

_PROSE_TWO_LETTER_WORDS = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is",
    "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up",
    "us", "we",
}

# Strict character whitelist: digits, ASCII letters, basic arithmetic, parens, '=', '.', whitespace.
_ALLOWED_CHAR_RE = re.compile(r"^[0-9A-Za-z+\-*/^().=\s]+$")
# Disallow attribute-like dots (dots must be flanked by digits: digit.digit).
_BAD_DOT_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")

MAX_EXPR_LENGTH = 200
MAX_PAREN_DEPTH = 16
MAX_EXPONENT_ABS = 12


@dataclass(frozen=True)
class Token:
    kind: str  # NUMBER, VAR, PLUS, MINUS, STAR, SLASH, POW, LPAREN, RPAREN, EOF
    value: str


class ParseRejectionError(Exception):
    """Raised on syntax errors, unsupported constructs, or unsafe input."""

    def __init__(self, message: str, status: str = "syntax_error") -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def normalize_unicode_math(text: str) -> str:
    """Normalize common Unicode math characters into plain ASCII math."""
    replacements = {
        "\u2212": "-",  # minus sign
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u00d7": "*",  # multiplication sign
        "\u00b7": "*",  # middle dot
        "\u22c5": "*",  # dot operator
        "\u00f7": "/",  # division sign
        "\u00b2": "^2",
        "\u00b3": "^3",
        "\u2070": "^0",
        "\u00b9": "^1",
        "\u2074": "^4",
    }
    out = text.strip()
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return re.sub(r"\s+", " ", out)


def _tokenize(text: str) -> list[Token]:
    """Tokenize a single algebraic side using a strict whitelist."""
    cleaned = normalize_unicode_math(text)
    if not cleaned:
        raise ParseRejectionError("Empty expression.", "syntax_error")
    if len(cleaned) > MAX_EXPR_LENGTH:
        raise ParseRejectionError("Expression exceeds maximum allowed length.", "unsafe_rejected")
    if not _ALLOWED_CHAR_RE.match(cleaned):
        raise ParseRejectionError("Contains unsupported or disallowed characters.", "unsafe_rejected")
    if _BAD_DOT_RE.search(cleaned):
        raise ParseRejectionError("Invalid decimal point placement.", "unsafe_rejected")
    if re.search(r"[A-Za-z]\s+[A-Za-z]", cleaned):
        raise ParseRejectionError("Missing operator between adjacent variables.", "syntax_error")

    tokens: list[Token] = []
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit():
            start = i
            dot_count = 0
            while i < n and (cleaned[i].isdigit() or cleaned[i] == "."):
                if cleaned[i] == ".":
                    dot_count += 1
                    if dot_count > 1:
                        raise ParseRejectionError("Malformed decimal number.", "syntax_error")
                i += 1
            num_str = cleaned[start:i]
            if num_str.endswith(".") or num_str.startswith("."):
                raise ParseRejectionError("Malformed decimal number.", "syntax_error")
            tokens.append(Token("NUMBER", num_str))
            continue
        if ch.isalpha():
            start = i
            while i < n and cleaned[i].isalpha():
                i += 1
            word = cleaned[start:i]
            if len(word) >= 3:
                raise ParseRejectionError(
                    f"Unsupported identifier or function '{word}'; only single-letter variables are allowed.",
                    "unsafe_rejected",
                )
            if len(word) == 2 and word.lower() in _PROSE_TWO_LETTER_WORDS:
                raise ParseRejectionError(
                    f"Unexpected word '{word}' in math expression.",
                    "syntax_error",
                )
            # Split 2-letter algebraic product like 'ab' into 'a' and 'b' for implicit multiplication
            for letter in word:
                if letter not in ALLOWED_SYMBOLS:
                    raise ParseRejectionError(f"Unsupported variable '{letter}'.", "unsafe_rejected")
                tokens.append(Token("VAR", letter))
            continue
        if ch == "+":
            tokens.append(Token("PLUS", "+"))
            i += 1
            continue
        if ch == "-":
            tokens.append(Token("MINUS", "-"))
            i += 1
            continue
        if ch == "*":
            if i + 1 < n and cleaned[i + 1] == "*":
                tokens.append(Token("POW", "**"))
                i += 2
            else:
                tokens.append(Token("STAR", "*"))
                i += 1
            continue
        if ch == "/":
            if i + 1 < n and cleaned[i + 1] == "/":
                raise ParseRejectionError("Floor division '//' is not supported.", "syntax_error")
            tokens.append(Token("SLASH", "/"))
            i += 1
            continue
        if ch == "^":
            tokens.append(Token("POW", "^"))
            i += 1
            continue
        if ch == "(":
            tokens.append(Token("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(Token("RPAREN", ")"))
            i += 1
            continue
        raise ParseRejectionError(f"Unexpected character '{ch}'.", "unsafe_rejected")

    tokens.append(Token("EOF", ""))
    return tokens


class _RecursiveDescentMathParser:
    """Restricted recursive-descent parser constructing SymPy expressions safely.

    Grammar:
        expr            := term ( ('+' | '-') term )*
        term            := factor ( ('*' | '/' | implicit_mul) factor )*
        factor          := ('+' | '-') factor | power
        power           := primary ( ('^' | '**') bounded_int_exp )?
        primary         := NUMBER | VAR | '(' expr ')'
        bounded_int_exp := '(' ('+' | '-')? INTEGER ')' | ('+' | '-')? INTEGER
    """

    def __init__(self, tokens: list[Token], evaluate: bool = True) -> None:
        self.tokens = tokens
        self.pos = 0
        self.evaluate = evaluate
        self.paren_depth = 0

    def _peek(self) -> Token:
        return self.tokens[self.pos]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> sp.Expr:
        result = self._parse_expr()
        if self._peek().kind != "EOF":
            raise ParseRejectionError(
                f"Unexpected token '{self._peek().value}'.",
                "syntax_error",
            )
        return result

    def _parse_expr(self) -> sp.Expr:
        left = self._parse_term()
        while self._peek().kind in ("PLUS", "MINUS"):
            op = self._advance()
            right = self._parse_term()
            if op.kind == "PLUS":
                left = sp.Add(left, right, evaluate=self.evaluate)
            else:
                neg_right = self._negate_expr(right)
                left = sp.Add(left, neg_right, evaluate=self.evaluate)
        return left

    def _parse_term(self) -> sp.Expr:
        left = self._parse_factor()
        while True:
            nxt = self._peek()
            if nxt.kind == "STAR":
                self._advance()
                right = self._parse_factor()
                left = sp.Mul(left, right, evaluate=self.evaluate)
            elif nxt.kind == "SLASH":
                self._advance()
                den_start = self.pos
                right = self._parse_factor()
                den_end = self.pos
                if right.free_symbols or any(
                    tok.kind == "VAR" for tok in self.tokens[den_start:den_end]
                ):
                    raise ParseRejectionError(
                        "Variable denominators are outside MVP scope.",
                        "unsupported",
                    )
                left = self._divide_expr(left, right)
            elif nxt.kind in ("VAR", "LPAREN", "NUMBER"):
                # Implicit multiplication: e.g., 2x, 2(x+3), (x+2)(x-3), (x+1)2
                # Disallow implicit multiplication of two adjacent number literals like "2 3"
                if nxt.kind == "NUMBER" and self.tokens[self.pos - 1].kind == "NUMBER":
                    raise ParseRejectionError("Missing operator between numbers.", "syntax_error")
                right = self._parse_factor()
                left = sp.Mul(left, right, evaluate=self.evaluate)
            else:
                break
        return left

    def _parse_factor(self) -> sp.Expr:
        nxt = self._peek()
        if nxt.kind == "PLUS":
            self._advance()
            return self._parse_factor()
        if nxt.kind == "MINUS":
            self._advance()
            inner = self._parse_factor()
            return self._negate_expr(inner)
        return self._parse_power()

    def _parse_power(self) -> sp.Expr:
        base_start = self.pos
        base = self._parse_primary()
        base_end = self.pos
        if self._peek().kind == "POW":
            self._advance()
            exp_val = self._parse_bounded_int_exponent()
            if self._peek().kind == "POW":
                raise ParseRejectionError(
                    "Chained exponents are not supported in MVP scope.",
                    "unsupported",
                )
            if exp_val < 0 and (
                base.free_symbols
                or any(tok.kind == "VAR" for tok in self.tokens[base_start:base_end])
            ):
                raise ParseRejectionError(
                    "Negative exponents on variable expressions are outside MVP scope.",
                    "unsupported",
                )
            if base == sp.Integer(0) and exp_val <= 0:
                raise ParseRejectionError("Zero raised to a non-positive power is undefined.", "syntax_error")
            return sp.Pow(base, sp.Integer(exp_val), evaluate=self.evaluate)
        return base

    def _parse_bounded_int_exponent(self) -> int:
        has_parens = False
        if self._peek().kind == "LPAREN":
            has_parens = True
            self.paren_depth += 1
            if self.paren_depth > MAX_PAREN_DEPTH:
                raise ParseRejectionError("Excessive parenthesis nesting depth.", "unsafe_rejected")
            self._advance()

        sign = 1
        if self._peek().kind == "PLUS":
            self._advance()
        elif self._peek().kind == "MINUS":
            sign = -1
            self._advance()

        num_tok = self._peek()
        if num_tok.kind != "NUMBER" or "." in num_tok.value:
            raise ParseRejectionError(
                "Exponents must be bounded integers (e.g., x^2).",
                "unsupported",
            )
        self._advance()

        if has_parens:
            if self._peek().kind != "RPAREN":
                raise ParseRejectionError("Expected closing ')' in exponent.", "syntax_error")
            self._advance()
            self.paren_depth -= 1

        exp_int = sign * int(num_tok.value)
        if abs(exp_int) > MAX_EXPONENT_ABS:
            raise ParseRejectionError(
                f"Exponent magnitude {abs(exp_int)} exceeds safe limit ({MAX_EXPONENT_ABS}).",
                "unsafe_rejected",
            )
        return exp_int

    def _parse_primary(self) -> sp.Expr:
        tok = self._peek()
        if tok.kind == "NUMBER":
            self._advance()
            if "." in tok.value:
                frac = Fraction(tok.value)
                return sp.Rational(frac.numerator, frac.denominator)
            return sp.Integer(int(tok.value))
        if tok.kind == "VAR":
            self._advance()
            return ALLOWED_SYMBOLS[tok.value]
        if tok.kind == "LPAREN":
            self._advance()
            self.paren_depth += 1
            if self.paren_depth > MAX_PAREN_DEPTH:
                raise ParseRejectionError("Excessive parenthesis nesting depth.", "unsafe_rejected")
            if self._peek().kind == "RPAREN":
                raise ParseRejectionError("Empty parentheses are invalid.", "syntax_error")
            expr = self._parse_expr()
            if self._peek().kind != "RPAREN":
                raise ParseRejectionError("Missing closing ')'.", "syntax_error")
            self._advance()
            self.paren_depth -= 1
            return expr
        raise ParseRejectionError(
            f"Expected number, variable, or '(', got '{tok.value or 'end of input'}'.",
            "syntax_error",
        )

    def _negate_expr(self, expr: sp.Expr) -> sp.Expr:
        if isinstance(expr, sp.Integer):
            return sp.Integer(-int(expr))
        if isinstance(expr, sp.Rational):
            return sp.Rational(-expr.p, expr.q)
        return sp.Mul(sp.Integer(-1), expr, evaluate=self.evaluate)

    def _divide_expr(self, left: sp.Expr, right: sp.Expr) -> sp.Expr:
        if right == sp.Integer(0) or (self.evaluate and sp.simplify(right) == 0):
            raise ParseRejectionError("Division by zero is undefined.", "syntax_error")
        if isinstance(left, sp.Integer) and isinstance(right, sp.Integer):
            return sp.Rational(int(left), int(right))
        inv_right = sp.Pow(right, sp.Integer(-1), evaluate=self.evaluate)
        return sp.Mul(left, inv_right, evaluate=self.evaluate)


def _parse_single_side(
    side_text: str, evaluate: bool = True
) -> Tuple[Optional[sp.Expr], Optional[str], str]:
    """Safely parse one side of an equation or a standalone expression without eval()."""
    try:
        tokens = _tokenize(side_text)
        parser = _RecursiveDescentMathParser(tokens, evaluate=evaluate)
        expr = parser.parse()
        return expr, None, "ok"
    except ParseRejectionError as exc:
        return None, exc.message, exc.status
    except RecursionError:
        return None, "Expression nesting exceeded parser recursion limit.", "unsafe_rejected"
    except Exception as exc:
        return None, f"Could not parse expression: {exc}", "syntax_error"


def parse_to_sympy(
    expr_text: str, evaluate: bool = True
) -> Tuple[Optional[Union[sp.Eq, sp.Expr]], Optional[str], str]:
    """Parse raw math text into a SymPy Eq or Expr using the restricted parser.

    Returns:
        (sympy_obj, error_message, status) where status is one of
        'parsed', 'syntax_error', 'unsafe_rejected', 'unsupported'.
    """
    normalized = normalize_unicode_math(expr_text)
    if not normalized:
        return None, "Expression is empty.", "syntax_error"

    eq_count = normalized.count("=")
    if eq_count > 1:
        return (
            None,
            "Multiple '=' signs on one line; please split into separate steps.",
            "syntax_error",
        )

    if eq_count == 1:
        lhs_text, rhs_text = normalized.split("=", 1)
        lhs_expr, lhs_err, lhs_kind = _parse_single_side(lhs_text, evaluate=evaluate)
        if lhs_err or lhs_expr is None:
            return None, f"Left-hand side error: {lhs_err}", lhs_kind
        rhs_expr, rhs_err, rhs_kind = _parse_single_side(rhs_text, evaluate=evaluate)
        if rhs_err or rhs_expr is None:
            return None, f"Right-hand side error: {rhs_err}", rhs_kind

        eq = sp.Eq(lhs_expr, rhs_expr, evaluate=False)
        vars_in_eq = sorted(str(s) for s in eq.free_symbols)
        if len(vars_in_eq) > 1:
            return (
                eq,
                f"Multi-variable equations ({', '.join(vars_in_eq)}) are outside MVP scope.",
                "unsupported",
            )
        return eq, None, "parsed"

    expr, err, kind = _parse_single_side(normalized, evaluate=evaluate)
    if err or expr is None:
        return None, err, kind
    return expr, None, "parsed"


def parse_math_step(expr_text: str, step_number: int) -> ParsedStep:
    """Convert raw extracted or edited math text into a ParsedStep contract."""
    sympy_obj, err, status = parse_to_sympy(expr_text)
    if status != "parsed" or sympy_obj is None:
        return ParsedStep(
            step_number=step_number,
            raw_input_text=expr_text,
            parse_status=status,  # type: ignore[arg-type]
            variables=sorted(str(s) for s in sympy_obj.free_symbols) if sympy_obj is not None else [],
            parse_error=err,
        )

    step_kind = "equation" if isinstance(sympy_obj, sp.Eq) else "expression"
    variables = sorted(str(s) for s in sympy_obj.free_symbols)
    return ParsedStep(
        step_number=step_number,
        raw_input_text=expr_text,
        parse_status="parsed",
        step_kind=step_kind,
        canonical_str=str(sympy_obj),
        canonical_latex=sp.latex(sympy_obj),
        variables=variables,
        parse_error=None,
    )


def extract_math_candidate(student_message: str) -> Optional[str]:
    """Extract a candidate algebraic equation or expression from natural-language chat.

    Returns the candidate string only if it passes the restricted parser cleanly.
    """
    cleaned = normalize_unicode_math(student_message).strip(" ?!.,;:\"'")
    if not cleaned:
        return None

    # 1. Direct full-message parse
    _, _, status = parse_to_sympy(cleaned)
    if status == "parsed":
        return cleaned

    # 2. Look for an equation embedded in prose, scanning outward from '='
    if "=" in cleaned:
        parts = cleaned.split("=")
        if len(parts) == 2:
            lhs_tokens = parts[0].strip().split()
            rhs_tokens = parts[1].strip().split()
            best_lhs = None
            for i in range(len(lhs_tokens)):
                cand_lhs = " ".join(lhs_tokens[i:])
                _, _, l_status = parse_to_sympy(cand_lhs)
                if l_status == "parsed":
                    best_lhs = cand_lhs
                    break
            best_rhs = None
            for j in range(len(rhs_tokens), 0, -1):
                cand_rhs = " ".join(rhs_tokens[:j]).strip(" ?!.,;:\"'")
                _, _, r_status = parse_to_sympy(cand_rhs)
                if r_status == "parsed":
                    best_rhs = cand_rhs
                    break
            if best_lhs and best_rhs:
                eq_candidate = f"{best_lhs} = {best_rhs}"
                _, _, eq_status = parse_to_sympy(eq_candidate)
                if eq_status == "parsed":
                    return eq_candidate

    # 3. Look for a standalone mathematical expression span containing operators
    # (ignore bare signed numbers like "-4" inside prose questions such as "why does -4 change?")
    expr_matches = re.findall(
        r"([0-9A-Za-z()+\-*/^.\s]{2,80})",
        cleaned,
    )
    for match in reversed(expr_matches):
        tokens = match.strip().split()
        for i in range(len(tokens)):
            for j in range(len(tokens), i, -1):
                cand = " ".join(tokens[i:j]).strip(" ?!.,;:\"'")
                if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cand.replace(" ", "")):
                    continue
                if any(op in cand for op in "+-*/^"):
                    _, _, m_status = parse_to_sympy(cand)
                    if m_status == "parsed":
                        return cand

    return None
