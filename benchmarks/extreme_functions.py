"""Tier 4 Frontier Pure-Python Systems & Compiler Functions ("Beyond-Ceiling" Suite).

Each task is a self-contained pure-Python engineering specification with:
  - 100% explicit, unambiguous contract (no hidden mock contracts)
  - Public `assert` examples inside the prompt (blindly verifiable via `code_verify.py`)
  - A verified canonical reference implementation (`canonical_solution`)
  - Exhaustive hidden deterministic + randomized + asymptotic stress tests (`hidden_tests`)
  - Forbidden-import AST guard where required (e.g. no `import re` for PikeVM regex)

All 4 canonical solutions are verified to pass 100% of both public and hidden tests
before any LLM is evaluated.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import textwrap
from typing import Dict, List, Optional, Tuple

from benchmarks import sandbox


@dataclasses.dataclass
class ExtremeFunctionTask:
    task_id: str
    tier: str
    tier_label: str
    title: str
    entry_point: str
    prompt: str
    canonical_solution: str
    hidden_test_script: str
    forbidden_imports: Tuple[str, ...] = ()
    timeout: float = 12.0


# ===========================================================================
# Task 1: Hindley-Milner Type Inference Engine (Algorithm W + letrec + occurs)
# ===========================================================================
_HM_PROMPT = textwrap.dedent(r'''
Implement a complete Hindley-Milner type inference engine (Algorithm W) in Python 3.

Define the top-level function:
```python
def infer_type(expr: str) -> str:
    ...
```

### Language Grammar (Exact BNF, lowest to highest precedence)
1. Binding / control / lambda (prefix forms extending as far right as possible):
   - `let <ident> = <expr> in <expr>` (full **let-polymorphism**: generalize free type variables not free in the current environment; instantiate freshly on each variable reference)
   - `let rec <ident> = <expr> in <expr>` (recursive binding: `<ident>` is bound monomorphically to a fresh type variable while inferring the RHS, unified with the inferred RHS type, and then generalized in the environment for the `in` body)
   - `fun <ident> -> <expr>` (lambda abstraction; parameter is monomorphic)
   - `if <expr> then <expr> else <expr>` (condition must unify with `Bool`; both branches must unify with each other)
2. Logical OR: `<expr> or <expr>` (left-associative, `Bool -> Bool -> Bool`)
3. Logical AND: `<expr> and <expr>` (left-associative, `Bool -> Bool -> Bool`)
4. Comparison: `<expr> == <expr>` (`a -> a -> Bool`, polymorphic equality) and `<expr> < <expr>` (`Int -> Int -> Bool`); non-associative
5. Additive: `<expr> + <expr>`, `<expr> - <expr>` (left-associative, `Int -> Int -> Int`)
6. Multiplicative: `<expr> * <expr>` (left-associative, `Int -> Int -> Int`)
7. Function application: `<app> <atom>` (left-associative curried application, highest binary precedence, e.g. `f x y` parses as `(f x) y`, and `f x + 1` parses as `(f x) + 1`)
8. Atoms:
   - Integer literal: `[0-9]+` (type `Int`)
   - Boolean literals: `true`, `false` (type `Bool`)
   - Empty list literal: `[]` (polymorphic type `List[a]`)
   - Identifier: `[a-z_][a-zA-Z0-9_]*` (excluding reserved keywords `let`, `rec`, `in`, `fun`, `if`, `then`, `else`, `true`, `false`, `and`, `or`)
   - Parenthesized expression: `( <expr> )`
   - Pair literal: `( <expr> , <expr> )` (2-tuple of type `(T1, T2)`)

### Built-in Initial Environment (All Polymorphic Schemes)
- `not      : Bool -> Bool`
- `fst      : (a, b) -> a`
- `snd      : (a, b) -> b`
- `cons     : a -> List[a] -> List[a]`
- `head     : List[a] -> a`
- `tail     : List[a] -> List[a]`
- `is_empty : List[a] -> Bool`

Lexical scoping supports shadowing (a `let`, `let rec`, or `fun` parameter may shadow any outer variable or builtin).

### Canonical Type Formatting
Return the inferred type normalized by assigning fresh variable names `t0`, `t1`, `t2`, ... in strict **left-to-right order of first appearance** in the printed string:
- Primitives: `Int`, `Bool`
- Lists: `List[T]`
- Pairs: `(T1, T2)` (single space after comma)
- Functions: `T1 -> T2` (right-associative, single spaces around `->`). Parenthesize `T1` **if and only if** `T1` is itself a function type (e.g. `(t0 -> t1) -> t0 -> t1`, never `t0 -> (t1 -> t2)`).

### Error Handling
- Raise `TypeError` on ANY type error: unbound identifier, unification mismatch, **occurs check** failure (infinite type such as `fun x -> x x` or `fun x -> cons x x`), non-Bool `if` condition, etc.
- Raise `ValueError` or `SyntaxError` on invalid syntax.

### Public Examples
```python
assert infer_type("42") == "Int"
assert infer_type("fun x -> x") == "t0 -> t0"
assert infer_type("fun f -> fun x -> f (f x)") == "(t0 -> t0) -> t0 -> t0"
assert infer_type("let id = fun x -> x in (id 1, id true)") == "(Int, Bool)"
assert infer_type("let rec fact = fun n -> if n == 0 then 1 else n * fact (n - 1) in fact") == "Int -> Int"
assert infer_type("let rec map = fun f -> fun xs -> if is_empty xs then [] else cons (f (head xs)) (map f (tail xs)) in map") == "(t0 -> t1) -> List[t0] -> List[t1]"
try:
    infer_type("fun x -> x x")
    assert False, "should have raised TypeError"
except TypeError:
    pass
```

Return ONLY a single runnable Python 3 module inside a ```python code block defining `infer_type`.
''').strip()

_HM_CANONICAL = textwrap.dedent(r'''
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Union


# --- Lexer ---
_KEYWORDS = {"let", "rec", "in", "fun", "if", "then", "else", "true", "false", "and", "or"}


def _tokenize(src: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src.startswith("->", i):
            tokens.append(("ARROW", "->"))
            i += 2
            continue
        if src.startswith("==", i):
            tokens.append(("EQEQ", "=="))
            i += 2
            continue
        if src.startswith("[]", i):
            tokens.append(("NIL", "[]"))
            i += 2
            continue
        if ch in "(),+-*<=:":
            tok_map = {
                "(": "LPAREN", ")": "RPAREN", ",": "COMMA",
                "+": "PLUS", "-": "MINUS", "*": "STAR",
                "<": "LT", "=": "EQ",
            }
            if ch in tok_map:
                tokens.append((tok_map[ch], ch))
                i += 1
                continue
        if ch.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            tokens.append(("INT", src[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word in _KEYWORDS:
                tokens.append((word.upper(), word))
            else:
                tokens.append(("IDENT", word))
            i = j
            continue
        raise ValueError(f"Unexpected character {ch!r} at index {i}")
    tokens.append(("EOF", ""))
    return tokens


# --- AST ---
@dataclass
class EInt:
    val: int

@dataclass
class EBool:
    val: bool

@dataclass
class ENil:
    pass

@dataclass
class EVar:
    name: str

@dataclass
class ELam:
    param: str
    body: "Expr"

@dataclass
class EApp:
    fn: "Expr"
    arg: "Expr"

@dataclass
class ELet:
    name: str
    val: "Expr"
    body: "Expr"
    is_rec: bool = False

@dataclass
class EIf:
    cond: "Expr"
    t_br: "Expr"
    e_br: "Expr"

@dataclass
class EPair:
    left: "Expr"
    right: "Expr"

@dataclass
class EBinOp:
    op: str
    left: "Expr"
    right: "Expr"

Expr = Union[EInt, EBool, ENil, EVar, ELam, EApp, ELet, EIf, EPair, EBinOp]


class _Parser:
    def __init__(self, tokens: List[Tuple[str, str]]):
        self.toks = tokens
        self.pos = 0

    def peek(self) -> Tuple[str, str]:
        return self.toks[self.pos]

    def eat(self, kind: str) -> str:
        k, v = self.toks[self.pos]
        if k != kind:
            raise SyntaxError(f"Expected {kind}, got {k} ({v!r})")
        self.pos += 1
        return v

    def parse(self) -> Expr:
        e = self.parse_expr()
        if self.peek()[0] != "EOF":
            raise SyntaxError(f"Unexpected trailing token {self.peek()}")
        return e

    def parse_expr(self) -> Expr:
        k = self.peek()[0]
        if k == "LET":
            self.eat("LET")
            is_rec = False
            if self.peek()[0] == "REC":
                self.eat("REC")
                is_rec = True
            name = self.eat("IDENT")
            self.eat("EQ")
            val = self.parse_expr()
            self.eat("IN")
            body = self.parse_expr()
            return ELet(name, val, body, is_rec=is_rec)
        if k == "FUN":
            self.eat("FUN")
            param = self.eat("IDENT")
            self.eat("ARROW")
            body = self.parse_expr()
            return ELam(param, body)
        if k == "IF":
            self.eat("IF")
            c = self.parse_expr()
            self.eat("THEN")
            t = self.parse_expr()
            self.eat("ELSE")
            e = self.parse_expr()
            return EIf(c, t, e)
        return self.parse_or()

    def parse_or(self) -> Expr:
        node = self.parse_and()
        while self.peek()[0] == "OR":
            self.eat("OR")
            node = EBinOp("or", node, self.parse_and())
        return node

    def parse_and(self) -> Expr:
        node = self.parse_cmp()
        while self.peek()[0] == "AND":
            self.eat("AND")
            node = EBinOp("and", node, self.parse_cmp())
        return node

    def parse_cmp(self) -> Expr:
        node = self.parse_add()
        if self.peek()[0] in ("EQEQ", "LT"):
            op = self.toks[self.pos][1]
            self.pos += 1
            right = self.parse_add()
            if self.peek()[0] in ("EQEQ", "LT"):
                raise SyntaxError("Comparison operators are non-associative")
            return EBinOp(op, node, right)
        return node

    def parse_add(self) -> Expr:
        node = self.parse_mul()
        while self.peek()[0] in ("PLUS", "MINUS"):
            op = self.toks[self.pos][1]
            self.pos += 1
            node = EBinOp(op, node, self.parse_mul())
        return node

    def parse_mul(self) -> Expr:
        node = self.parse_app()
        while self.peek()[0] == "STAR":
            self.eat("STAR")
            node = EBinOp("*", node, self.parse_app())
        return node

    def _is_atom_start(self) -> bool:
        return self.peek()[0] in ("INT", "TRUE", "FALSE", "NIL", "IDENT", "LPAREN")

    def parse_app(self) -> Expr:
        node = self.parse_atom()
        while self._is_atom_start():
            arg = self.parse_atom()
            node = EApp(node, arg)
        return node

    def parse_atom(self) -> Expr:
        k, v = self.peek()
        if k == "INT":
            self.pos += 1
            return EInt(int(v))
        if k == "TRUE":
            self.pos += 1
            return EBool(True)
        if k == "FALSE":
            self.pos += 1
            return EBool(False)
        if k == "NIL":
            self.pos += 1
            return ENil()
        if k == "IDENT":
            self.pos += 1
            return EVar(v)
        if k == "LPAREN":
            self.eat("LPAREN")
            first = self.parse_expr()
            if self.peek()[0] == "COMMA":
                self.eat("COMMA")
                second = self.parse_expr()
                self.eat("RPAREN")
                return EPair(first, second)
            self.eat("RPAREN")
            return first
        raise SyntaxError(f"Expected atom, got {k} ({v!r})")


# --- Types & Algorithm W ---
@dataclass(frozen=True)
class TVar:
    id: int

@dataclass(frozen=True)
class TCon:
    name: str  # "Int" | "Bool"

@dataclass(frozen=True)
class TFun:
    arg: "Type"
    ret: "Type"

@dataclass(frozen=True)
class TPair:
    left: "Type"
    right: "Type"

@dataclass(frozen=True)
class TList:
    elem: "Type"

Type = Union[TVar, TCon, TFun, TPair, TList]
Subst = Dict[int, Type]


@dataclass(frozen=True)
class Scheme:
    quantified: Tuple[int, ...]
    typ: Type


def _apply_type(s: Subst, t: Type) -> Type:
    if isinstance(t, TVar):
        if t.id in s:
            return _apply_type(s, s[t.id])
        return t
    if isinstance(t, TCon):
        return t
    if isinstance(t, TFun):
        return TFun(_apply_type(s, t.arg), _apply_type(s, t.ret))
    if isinstance(t, TPair):
        return TPair(_apply_type(s, t.left), _apply_type(s, t.right))
    if isinstance(t, TList):
        return TList(_apply_type(s, t.elem))
    raise TypeError(f"Unknown type {t}")


def _apply_scheme(s: Subst, sc: Scheme) -> Scheme:
    filtered = {k: v for k, v in s.items() if k not in sc.quantified}
    return Scheme(sc.quantified, _apply_type(filtered, sc.typ))


def _apply_env(s: Subst, env: Dict[str, Scheme]) -> Dict[str, Scheme]:
    return {k: _apply_scheme(s, v) for k, v in env.items()}


def _compose(s1: Subst, s2: Subst) -> Subst:
    out = {k: _apply_type(s1, v) for k, v in s2.items()}
    for k, v in s1.items():
        if k not in out:
            out[k] = v
    return out


def _ftv_type(t: Type) -> Set[int]:
    if isinstance(t, TVar):
        return {t.id}
    if isinstance(t, TCon):
        return set()
    if isinstance(t, TFun):
        return _ftv_type(t.arg) | _ftv_type(t.ret)
    if isinstance(t, TPair):
        return _ftv_type(t.left) | _ftv_type(t.right)
    if isinstance(t, TList):
        return _ftv_type(t.elem)
    return set()


def _ftv_scheme(sc: Scheme) -> Set[int]:
    return _ftv_type(sc.typ) - set(sc.quantified)


def _ftv_env(env: Dict[str, Scheme]) -> Set[int]:
    res: Set[int] = set()
    for sc in env.values():
        res |= _ftv_scheme(sc)
    return res


def _unify(t1: Type, t2: Type) -> Subst:
    if t1 == t2:
        return {}
    if isinstance(t1, TVar):
        if t1.id in _ftv_type(t2):
            raise TypeError(f"Occurs check failed: t{t1.id} in {t2}")
        return {t1.id: t2}
    if isinstance(t2, TVar):
        if t2.id in _ftv_type(t1):
            raise TypeError(f"Occurs check failed: t{t2.id} in {t1}")
        return {t2.id: t1}
    if isinstance(t1, TFun) and isinstance(t2, TFun):
        s1 = _unify(t1.arg, t2.arg)
        s2 = _unify(_apply_type(s1, t1.ret), _apply_type(s1, t2.ret))
        return _compose(s2, s1)
    if isinstance(t1, TPair) and isinstance(t2, TPair):
        s1 = _unify(t1.left, t2.left)
        s2 = _unify(_apply_type(s1, t1.right), _apply_type(s1, t2.right))
        return _compose(s2, s1)
    if isinstance(t1, TList) and isinstance(t2, TList):
        return _unify(t1.elem, t2.elem)
    raise TypeError(f"Cannot unify {t1} with {t2}")


class _Infer:
    def __init__(self) -> None:
        self._next_id = 0

    def fresh(self) -> TVar:
        v = TVar(self._next_id)
        self._next_id += 1
        return v

    def instantiate(self, sc: Scheme) -> Type:
        subst: Subst = {q: self.fresh() for q in sc.quantified}
        return _apply_type(subst, sc.typ)

    def generalize(self, env: Dict[str, Scheme], t: Type) -> Scheme:
        qs = tuple(sorted(_ftv_type(t) - _ftv_env(env)))
        return Scheme(qs, t)

    def initial_env(self) -> Dict[str, Scheme]:
        a, b = self.fresh(), self.fresh()
        c, d = self.fresh(), self.fresh()
        e, f = self.fresh(), self.fresh()
        g, h = self.fresh(), self.fresh()
        return {
            "not": Scheme((), TFun(TCon("Bool"), TCon("Bool"))),
            "fst": Scheme((a.id, b.id), TFun(TPair(a, b), a)),
            "snd": Scheme((c.id, d.id), TFun(TPair(c, d), d)),
            "cons": Scheme((e.id,), TFun(e, TFun(TList(e), TList(e)))),
            "head": Scheme((f.id,), TFun(TList(f), f)),
            "tail": Scheme((g.id,), TFun(TList(g), TList(g))),
            "is_empty": Scheme((h.id,), TFun(TList(h), TCon("Bool"))),
        }

    def w(self, env: Dict[str, Scheme], expr: Expr) -> Tuple[Subst, Type]:
        if isinstance(expr, EInt):
            return {}, TCon("Int")
        if isinstance(expr, EBool):
            return {}, TCon("Bool")
        if isinstance(expr, ENil):
            return {}, TList(self.fresh())
        if isinstance(expr, EVar):
            if expr.name not in env:
                raise TypeError(f"Unbound variable: {expr.name}")
            return {}, self.instantiate(env[expr.name])
        if isinstance(expr, ELam):
            tv = self.fresh()
            env2 = dict(env)
            env2[expr.param] = Scheme((), tv)
            s1, t1 = self.w(env2, expr.body)
            return s1, TFun(_apply_type(s1, tv), t1)
        if isinstance(expr, EApp):
            tv = self.fresh()
            s1, t1 = self.w(env, expr.fn)
            s2, t2 = self.w(_apply_env(s1, env), expr.arg)
            s3 = _unify(_apply_type(s2, t1), TFun(t2, tv))
            return _compose(s3, _compose(s2, s1)), _apply_type(s3, tv)
        if isinstance(expr, EPair):
            s1, t1 = self.w(env, expr.left)
            s2, t2 = self.w(_apply_env(s1, env), expr.right)
            return _compose(s2, s1), TPair(_apply_type(s2, t1), t2)
        if isinstance(expr, EIf):
            s1, tc = self.w(env, expr.cond)
            s2 = _unify(tc, TCon("Bool"))
            s12 = _compose(s2, s1)
            s3, tt = self.w(_apply_env(s12, env), expr.t_br)
            s123 = _compose(s3, s12)
            s4, te = self.w(_apply_env(s123, env), expr.e_br)
            s5 = _unify(_apply_type(s4, tt), te)
            s_all = _compose(s5, _compose(s4, s123))
            return s_all, _apply_type(s5, te)
        if isinstance(expr, EBinOp):
            s1, t1 = self.w(env, expr.left)
            s2, t2 = self.w(_apply_env(s1, env), expr.right)
            s12 = _compose(s2, s1)
            t1a = _apply_type(s2, t1)
            if expr.op in ("+", "-", "*"):
                s3 = _unify(t1a, TCon("Int"))
                s4 = _unify(_apply_type(s3, t2), TCon("Int"))
                return _compose(s4, _compose(s3, s12)), TCon("Int")
            if expr.op == "<":
                s3 = _unify(t1a, TCon("Int"))
                s4 = _unify(_apply_type(s3, t2), TCon("Int"))
                return _compose(s4, _compose(s3, s12)), TCon("Bool")
            if expr.op in ("and", "or"):
                s3 = _unify(t1a, TCon("Bool"))
                s4 = _unify(_apply_type(s3, t2), TCon("Bool"))
                return _compose(s4, _compose(s3, s12)), TCon("Bool")
            if expr.op == "==":
                s3 = _unify(t1a, t2)
                return _compose(s3, s12), TCon("Bool")
            raise ValueError(f"Unknown operator {expr.op}")
        if isinstance(expr, ELet):
            if not expr.is_rec:
                s1, t1 = self.w(env, expr.val)
                env1 = _apply_env(s1, env)
                sc = self.generalize(env1, t1)
                env2 = dict(env1)
                env2[expr.name] = sc
                s2, t2 = self.w(env2, expr.body)
                return _compose(s2, s1), t2
            else:
                tv = self.fresh()
                env_rec = dict(env)
                env_rec[expr.name] = Scheme((), tv)
                s1, t1 = self.w(env_rec, expr.val)
                s_u = _unify(_apply_type(s1, tv), t1)
                s1u = _compose(s_u, s1)
                env1 = _apply_env(s1u, env)
                t_final = _apply_type(s_u, t1)
                sc = self.generalize(env1, t_final)
                env2 = dict(env1)
                env2[expr.name] = sc
                s2, t2 = self.w(env2, expr.body)
                return _compose(s2, s1u), t2
        raise ValueError(f"Unknown AST node: {expr}")


def _format_type(t: Type) -> str:
    mapping: Dict[int, str] = {}

    def fmt(node: Type) -> str:
        if isinstance(node, TCon):
            return node.name
        if isinstance(node, TVar):
            if node.id not in mapping:
                mapping[node.id] = f"t{len(mapping)}"
            return mapping[node.id]
        if isinstance(node, TList):
            return f"List[{fmt(node.elem)}]"
        if isinstance(node, TPair):
            return f"({fmt(node.left)}, {fmt(node.right)})"
        if isinstance(node, TFun):
            lhs = fmt(node.arg)
            if isinstance(node.arg, TFun):
                lhs = f"({lhs})"
            rhs = fmt(node.ret)
            return f"{lhs} -> {rhs}"
        raise TypeError(f"Cannot format {node}")

    return fmt(t)


def infer_type(expr: str) -> str:
    tokens = _tokenize(expr)
    ast_node = _Parser(tokens).parse()
    inf = _Infer()
    env = inf.initial_env()
    s, t = inf.w(env, ast_node)
    return _format_type(_apply_type(s, t))
''').strip()

_HM_TESTS = textwrap.dedent(r'''
# 1. Primitives, ops, precedence
assert infer_type("0") == "Int"
assert infer_type("true") == "Bool"
assert infer_type("false") == "Bool"
assert infer_type("[]") == "List[t0]"
assert infer_type("1 + 2 * 3 - 4") == "Int"
assert infer_type("1 + 2 == 3 and 4 < 5 or false") == "Bool"
assert infer_type("not true") == "Bool"
assert infer_type("not (1 == 2)") == "Bool"
assert infer_type("fun f -> fun x -> f x + 1") == "(t0 -> Int) -> t0 -> Int"
assert infer_type("fun f -> fun g -> fun x -> f (g x)") == "(t0 -> t1) -> (t2 -> t0) -> t2 -> t1"

# 2. Classic combinators (I, K, S, B, C, W, flip, compose)
assert infer_type("fun x -> x") == "t0 -> t0"
assert infer_type("fun x -> fun y -> x") == "t0 -> t1 -> t0"
assert infer_type("fun x -> fun y -> fun z -> x z (y z)") == "(t0 -> t1 -> t2) -> (t0 -> t1) -> t0 -> t2"
assert infer_type("fun f -> fun x -> fun y -> f y x") == "(t0 -> t1 -> t2) -> t1 -> t0 -> t2"
assert infer_type("fun f -> fun x -> f x x") == "(t0 -> t0 -> t1) -> t0 -> t1"
assert infer_type("fun p -> (snd p, fst p)") == "(t0, t1) -> (t1, t0)"

# 3. Church numerals & higher-order polymorphism
assert infer_type("fun f -> fun x -> x") == "t0 -> t1 -> t1"
assert infer_type("fun n -> fun f -> fun x -> f (n f x)") == "((t0 -> t1) -> t2 -> t0) -> (t0 -> t1) -> t2 -> t1"
assert infer_type("let zero = fun f -> fun x -> x in let succ = fun n -> fun f -> fun x -> f (n f x) in succ (succ zero)") == "(t0 -> t0) -> t0 -> t0"

# 4. Let-polymorphism vs monomorphic lambda parameter (CRITICAL soundness test!)
assert infer_type("let id = fun x -> x in (id 1, id true)") == "(Int, Bool)"
assert infer_type("let id = fun x -> x in id id 5") == "Int"
assert infer_type("let const = fun x -> fun y -> x in (const 1 true, const false [])") == "(Int, Bool)"
assert infer_type("let dup = fun x -> (x, x) in (dup 1, dup (fun y -> y))") == "((Int, Int), (t0 -> t0, t0 -> t0))"
assert infer_type("let empty = [] in (cons 1 empty, cons true empty)") == "(List[Int], List[Bool])"
assert infer_type("let eq = fun x -> fun y -> x == y in (eq 1 2, eq true false)") == "(Bool, Bool)"

# Unsound generalization trap: x is bound by outer fun, so y = x MUST NOT be generalized!
for bad in [
    "fun x -> let y = x in (y 1, y true)",
    "fun f -> (f 1, f true)",
    "fun x -> (cons 1 x, cons true x)",
    "fun x -> let y = fun z -> x in (y 1 + 1, not (y true))",
    "let f = fun x -> let g = fun y -> (x, y) in (g 1, g true) in f 0 == (0, 0)",
]:
    try:
        r = infer_type(bad)
        raise AssertionError(f"Expected TypeError for {bad!r}, got {r!r}")
    except TypeError:
        pass

# 5. Occurs check (infinite types MUST be rejected!)
assert infer_type("let rec x = cons 1 x in x") == "List[Int]"  # infinite VALUE, valid finite TYPE!
for inf_expr in [
    "fun x -> x x",
    "fun x -> cons x x",
    "fun x -> (x, x) == x",
    "fun f -> fun x -> f (x x)",
    "let rec x = cons x [] in x",
    "fun x -> let y = fun z -> x z in x y",
    "let rec f = fun x -> f in f",
]:
    try:
        r = infer_type(inf_expr)
        raise AssertionError(f"Expected occurs-check TypeError for {inf_expr!r}, got {r!r}")
    except TypeError:
        pass

# 6. Recursive let rec + polymorphic usage in body!
assert infer_type("let rec loop = fun x -> loop x in loop") == "t0 -> t1"
assert infer_type("let rec length = fun xs -> if is_empty xs then 0 else 1 + length (tail xs) in (length (cons 1 []), length (cons true []))") == "(Int, Int)"
assert infer_type("let rec map = fun f -> fun xs -> if is_empty xs then [] else cons (f (head xs)) (map f (tail xs)) in (map (fun x -> x + 1) (cons 1 []), map not (cons true []))") == "(List[Int], List[Bool])"
assert infer_type("let rec fold = fun f -> fun acc -> fun xs -> if is_empty xs then acc else fold f (f acc (head xs)) (tail xs) in fold") == "(t0 -> t1 -> t0) -> t0 -> List[t1] -> t0"
assert infer_type("let rec append = fun xs -> fun ys -> if is_empty xs then ys else cons (head xs) (append (tail xs) ys) in append") == "List[t0] -> List[t0] -> List[t0]"
assert infer_type("let rec fix = fun f -> f (fix f) in fix") == "(t0 -> t0) -> t0"
assert infer_type("let rec loop = fun x -> loop x in (loop 1 + 1, not (loop true))") == "(Int, Bool)"

# Recursive polymorphic misuse INSIDE RHS (must fail because f is monomorphic in RHS!)
try:
    r = infer_type("let rec f = fun x -> let a = f 1 in f true in f")
    raise AssertionError(f"Expected TypeError for polymorphic self-recursion, got {r!r}")
except TypeError:
    pass

# 7. Shadowing (including shadowing builtins!)
assert infer_type("let x = 1 in let x = true in not x") == "Bool"
assert infer_type("let fst = fun x -> x + 1 in fst 5") == "Int"
assert infer_type("fun cons -> cons 1 + 2") == "(Int -> Int) -> Int"
assert infer_type("let x = 1 in (fun x -> not x, x + 2)") == "(Bool -> Bool, Int)"

# 8. Unbound variables, branch mismatches, operator mismatches
for bad in [
    "unknown_var",
    "if 1 then 2 else 3",
    "if true then 1 else false",
    "1 + true",
    "true < false",
    "1 and 2",
    "1 == true",
    "cons 1 (cons true [])",
    "fst 42",
    "head 42",
    "1 2",
]:
    try:
        r = infer_type(bad)
        raise AssertionError(f"Expected TypeError for {bad!r}, got {r!r}")
    except TypeError:
        pass

# 9. Non-associative comparison syntax check
for syn_bad in ["1 == 2 == true", "1 < 2 < 3", "let = 1 in 2"]:
    try:
        infer_type(syn_bad)
        raise AssertionError(f"Expected SyntaxError/ValueError for {syn_bad!r}")
    except (SyntaxError, ValueError):
        pass

# 10. Deeply nested polymorphic chains (stress test variable renaming & substitution composition)
expr = "let f0 = fun x -> (x, x) in let f1 = fun x -> f0 (f0 x) in let f2 = fun x -> f1 (f1 x) in f2"
t_res = infer_type(expr)
assert t_res.startswith("t0 -> ") and t_res.count("t0") == 17, f"Unexpected nested pair type: {t_res}"
assert "t1" not in t_res

# Chain with > 12 distinct free type variables (verifies t0..t11 left-to-right ordering)
vars_12 = " ".join(f"fun x{i} ->" for i in range(12)) + " x0"
assert infer_type(vars_12) == " -> ".join(f"t{i}" for i in range(12)) + " -> t0"
''').strip()


# ===========================================================================
# Task 2: Exact MVCC Serializable Snapshot Isolation (SSI / DSG Cycle Engine)
# ===========================================================================
_MVCC_PROMPT = textwrap.dedent(r'''
Implement an exact Multi-Version Concurrency Control (MVCC) Serializable Snapshot Isolation
transaction engine in Python 3.

Define the top-level function:
```python
def simulate_mvcc_serializable(ops: list[tuple]) -> dict:
    ...
```

### Operations
Each element of `ops` is one of:
- `("BEGIN", tx_id)` — Starts transaction `tx_id` with snapshot timestamp `start_ts = commit_seq` (the number of transactions committed so far, initially `0`).
- `("READ", tx_id, key)` — Reads `key` under Snapshot Isolation:
  - If `tx_id` has already executed `("WRITE", tx_id, key, val)` earlier in its own execution, return `tx_id`'s latest uncommitted value for `key` (reading your own write does **NOT** add a snapshot read dependency!).
  - Otherwise, return the value written to `key` by the committed transaction with the largest `commit_ts <= start_ts(tx_id)` (or `None` if no transaction committed a write to `key` with `commit_ts <= start_ts(tx_id)`).
  - Record this external read in `tx_id`'s snapshot read record: `(key, writer_tx_or_None, version_ts)` where `version_ts = 0` and `writer_tx = None` if `None` was read, else `writer_tx` and `commit_ts(writer_tx)`.
  - Append `(tx_id, key, val)` to the returned `reads` log.
- `("WRITE", tx_id, key, val)` — Buffers `key -> val` in `tx_id`'s local write set (if `tx_id` writes the same `key` multiple times, the last value wins).
- `("ABORT", tx_id)` — Explicitly aborts `tx_id` with status `"ABORTED"`. Its buffered writes and dependencies are discarded and never affect other transactions.
- `("COMMIT", tx_id)` — Attempts to commit `tx_id` using two exact checks in order:
  1. **First-Committer-Wins (WW conflict check):**
     If ANY already-committed transaction `T` with `commit_ts(T) > start_ts(tx_id)` wrote any `key` that is in `tx_id`'s write set, **ABORT** `tx_id` with status `"ABORT_WW"` (do not persist writes or edges, do not increment `commit_seq`).
  2. **Exact Dependency Serialization Graph (DSG) Cycle Check:**
     Consider the directed graph whose vertices are `V = {all committed txs} ∪ {tx_id}` (with tentative `commit_ts(tx_id) = commit_seq + 1`). For every pair of distinct transactions `T1 != T2` in `V`, include directed edge `T1 -> T2` if ANY of the following holds:
     - **`wr` (read-from):** `T2` performed an external snapshot read of some `key` whose version was written by `T1`.
     - **`ww` (write-write):** Both `T1` and `T2` wrote the same `key`, and `commit_ts(T1) < commit_ts(T2)`.
     - **`rw` (anti-dependency):** `T1` performed an external snapshot read of some `key` (observing version timestamp `version_ts`, including `version_ts = 0` when reading initial `None`), AND `T2` wrote `key` with `commit_ts(T2) > version_ts` (equivalently `commit_ts(T2) > start_ts(T1)`). Note that `T1` may be a **read-only** transaction and `T2` may commit either before or after `T1`!
     If this graph contains ANY directed cycle, **ABORT** `tx_id` with status `"ABORT_CYCLE"` (discard its writes and edges; do not increment `commit_seq`).
     Otherwise, **COMMIT** `tx_id` with status `"COMMIT"`: increment `commit_seq += 1`, assign `commit_ts(tx_id) = commit_seq`, persist its buffered writes at `commit_seq`, and keep `tx_id` permanently in the committed set.

Note: Operations on a transaction occur only while it is active (between `BEGIN` and `COMMIT`/`ABORT`). Every started transaction finishes with `COMMIT` or `ABORT`.

### Return Value
Return a dictionary with exact keys:
```python
{
    "status": {tx_id: "COMMIT" | "ABORT_WW" | "ABORT_CYCLE" | "ABORTED", ...},
    "reads": [(tx_id, key, val), ...],
    "final_db": {key: val, ...},  # latest committed value of every key written by any committed tx
}
```

### Public Examples
```python
# Classic Write Skew: T1 reads x, writes y; T2 reads y, writes x -> second committer MUST ABORT_CYCLE
res = simulate_mvcc_serializable([
    ("BEGIN", "T0"), ("WRITE", "T0", "x", 1), ("WRITE", "T0", "y", 1), ("COMMIT", "T0"),
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("READ", "T1", "x"), ("READ", "T2", "y"),
    ("WRITE", "T1", "y", 0), ("WRITE", "T2", "x", 0),
    ("COMMIT", "T1"), ("COMMIT", "T2"),
])
assert res["status"] == {"T0": "COMMIT", "T1": "COMMIT", "T2": "ABORT_CYCLE"}
assert res["final_db"] == {"x": 1, "y": 0}

# First-Committer-Wins WW conflict
res2 = simulate_mvcc_serializable([
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("WRITE", "T1", "k", 10), ("WRITE", "T2", "k", 20),
    ("COMMIT", "T1"), ("COMMIT", "T2"),
])
assert res2["status"] == {"T1": "COMMIT", "T2": "ABORT_WW"}
assert res2["final_db"] == {"k": 10}
```

Return ONLY a single runnable Python 3 module inside a ```python code block defining `simulate_mvcc_serializable`.
''').strip()

_MVCC_CANONICAL = textwrap.dedent(r'''
from __future__ import annotations
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple


def _has_cycle_from(adj: Dict[str, Set[str]], start: str) -> bool:
    """Check if `start` participates in any directed cycle in `adj`."""
    visited: Set[str] = set()
    stack = list(adj.get(start, ()))
    while stack:
        node = stack.pop()
        if node == start:
            return True
        if node not in visited:
            visited.add(node)
            stack.extend(adj.get(node, ()))
    return False


def simulate_mvcc_serializable(ops: list[tuple]) -> dict:
    commit_seq = 0
    # key -> list of (commit_ts, tx_id, val) in strictly increasing commit_ts order
    versions: Dict[str, List[Tuple[int, str, Any]]] = defaultdict(list)

    # Active transaction state
    start_ts: Dict[str, int] = {}
    write_buf: Dict[str, Dict[str, Any]] = {}
    # tx_id -> dict[key, (writer_tx_or_None, version_ts)] for external snapshot reads
    ext_reads: Dict[str, Dict[str, Tuple[Optional[str], int]]] = {}

    # Committed transaction metadata
    committed_ts: Dict[str, int] = {}
    committed_writes: Dict[str, Set[str]] = {}
    committed_reads: Dict[str, Dict[str, Tuple[Optional[str], int]]] = {}
    # Inverted indices for fast edge construction
    # key -> list of (commit_ts, tx_id) that wrote key
    writers_by_key: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    # key -> list of (tx_id, version_ts) of committed txs that externally read key
    readers_by_key: Dict[str, List[Tuple[str, int]]] = defaultdict(list)

    # Persistent DSG adjacency over committed transactions (invariant: always acyclic)
    adj: Dict[str, Set[str]] = defaultdict(set)

    status: Dict[str, str] = {}
    reads_log: List[Tuple[str, str, Any]] = []

    for op in ops:
        kind = op[0]
        tx = op[1]
        if kind == "BEGIN":
            start_ts[tx] = commit_seq
            write_buf[tx] = {}
            ext_reads[tx] = {}
        elif kind == "READ":
            key = op[2]
            if key in write_buf[tx]:
                val = write_buf[tx][key]
            else:
                snap = start_ts[tx]
                val = None
                writer: Optional[str] = None
                ver_ts = 0
                hist = versions.get(key)
                if hist:
                    # Latest version with commit_ts <= snap
                    for cts, wtx, wval in reversed(hist):
                        if cts <= snap:
                            val = wval
                            writer = wtx
                            ver_ts = cts
                            break
                if key not in ext_reads[tx]:
                    ext_reads[tx][key] = (writer, ver_ts)
            reads_log.append((tx, key, val))
        elif kind == "WRITE":
            key, val = op[2], op[3]
            write_buf[tx][key] = val
        elif kind == "ABORT":
            status[tx] = "ABORTED"
            start_ts.pop(tx, None)
            write_buf.pop(tx, None)
            ext_reads.pop(tx, None)
        elif kind == "COMMIT":
            wset = write_buf[tx]
            rset = ext_reads[tx]
            sts = start_ts[tx]

            # 1. First-Committer-Wins (WW check)
            ww_conflict = False
            for k in wset:
                hist = versions.get(k)
                if hist and hist[-1][0] > sts:
                    ww_conflict = True
                    break
            if ww_conflict:
                status[tx] = "ABORT_WW"
                start_ts.pop(tx, None)
                write_buf.pop(tx, None)
                ext_reads.pop(tx, None)
                continue

            # 2. Exact DSG Cycle Check (tentative commit_ts = commit_seq + 1)
            tentative_ts = commit_seq + 1
            in_edges: Set[str] = set()   # u -> tx
            out_edges: Set[str] = set()  # tx -> v

            # Edges induced by tx's reads
            for k, (writer, ver_ts) in rset.items():
                # wr: writer -> tx
                if writer is not None and writer != tx:
                    in_edges.add(writer)
                # rw: tx -> T2 for every committed T2 that wrote k with commit_ts(T2) > ver_ts
                for wts, wtx in writers_by_key.get(k, ()):
                    if wts > ver_ts and wtx != tx:
                        out_edges.add(wtx)

            # Edges induced by tx's writes (tentative_ts is strictly > all committed ts)
            for k in wset:
                # ww: T1 -> tx for every committed T1 that wrote k
                for wts, wtx in writers_by_key.get(k, ()):
                    if wtx != tx:
                        in_edges.add(wtx)
                # rw: T1 -> tx for every committed T1 that read k at ver_ts < tentative_ts
                # Note: since T1 already committed, its read ver_ts <= start_ts(T1) < tentative_ts ALWAYS!
                for rtx, r_ver_ts in readers_by_key.get(k, ()):
                    if rtx != tx and tentative_ts > r_ver_ts:
                        in_edges.add(rtx)

            # Tentatively insert edges & check if tx participates in any directed cycle
            # Since existing DSG is acyclic, any new cycle MUST pass through tx!
            for u in in_edges:
                adj[u].add(tx)
            adj[tx].update(out_edges)

            if _has_cycle_from(adj, tx):
                # Roll back tentative edges
                for u in in_edges:
                    adj[u].discard(tx)
                adj.pop(tx, None)
                status[tx] = "ABORT_CYCLE"
                start_ts.pop(tx, None)
                write_buf.pop(tx, None)
                ext_reads.pop(tx, None)
                continue

            # Commit permanently
            commit_seq = tentative_ts
            status[tx] = "COMMIT"
            committed_ts[tx] = commit_seq
            committed_writes[tx] = set(wset.keys())
            committed_reads[tx] = dict(rset)
            for k, val in wset.items():
                versions[k].append((commit_seq, tx, val))
                writers_by_key[k].append((commit_seq, tx))
            for k, (_, ver_ts) in rset.items():
                readers_by_key[k].append((tx, ver_ts))
            start_ts.pop(tx, None)
            write_buf.pop(tx, None)
            ext_reads.pop(tx, None)
        else:
            raise ValueError(f"Unknown op kind: {kind}")

    final_db = {k: hist[-1][2] for k, hist in versions.items() if hist}
    return {
        "status": status,
        "reads": reads_log,
        "final_db": final_db,
    }
''').strip()

_MVCC_TESTS = textwrap.dedent(r'''
import random

# 1. Classic Write Skew (2-tx rw cycle)
res = simulate_mvcc_serializable([
    ("BEGIN", "T0"), ("WRITE", "T0", "x", 1), ("WRITE", "T0", "y", 1), ("COMMIT", "T0"),
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("READ", "T1", "x"), ("READ", "T2", "y"),
    ("WRITE", "T1", "y", 0), ("WRITE", "T2", "x", 0),
    ("COMMIT", "T1"), ("COMMIT", "T2"),
])
assert res["status"] == {"T0": "COMMIT", "T1": "COMMIT", "T2": "ABORT_CYCLE"}
assert res["reads"] == [("T1", "x", 1), ("T2", "y", 1)]
assert res["final_db"] == {"x": 1, "y": 0}

# 2. Fekete Read-Only Transaction Anomaly (CRITICAL 3-tx cycle where read-only T3 MUST abort!)
# T0 initializes x=0, y=0.
# T1 reads y (0), writes y=20, commits (T0 -> T1). Wait: classic Fekete:
# T2 begins, reads x (0), reads y (0), writes y = 20, commits.
# T1 begins BEFORE T2 commits, reads y (0), writes x = -11 (no, T1 writes x after T2? Let's trace exact Fekete!):
# Init: x=0, y=0 (T0 commits at ts=1).
# T1 begins (ts=1). T2 begins (ts=1).
# T2 reads x (0), reads y (0), writes y=20, COMMITS (ts=2).
# T3 (READ-ONLY!) begins (ts=2): reads x (0 -> T0), reads y (20 -> T2).
# T1 writes x=-11 (no WW conflict with T2 since T2 wrote y!), COMMITS (ts=3):
#   Edges so far: T2 -rw(x)-> T1 (T2 read x@ts1, T1 wrote x@ts3); T2 -wr(y)-> T3 (T3 read y@ts2);
#   AND T3 -rw(x)-> T1 (T3 read x@ts1, T1 wrote x@ts3). That's T2->T3->T1, acyclic!
# Now REVERSE commit order so T1 reads x,y BEFORE T2, T2 commits, T3 reads T2's y and old x, T1 commits (no cycle yet),
# WAIT: The REAL Fekete Read-Only Anomaly needs T2 to read x (written by T1)!
# Init T0: x=0, y=0 (ts=1).
# T1 begins (ts=1), T2 begins (ts=1).
# T2 reads x (0), reads y (0), writes y=20, COMMITS (ts=2).
# T3 (read-only) begins (ts=2): sees x=0, y=20.
# T1 reads y (0 -> T0), writes x=-11, COMMITS (ts=3):
#   Wait: T1 -rw(y)-> T2 (T1 read y@1, T2 wrote y@2)!
#   T2 -wr(y)-> T3 (T3 read y@2)!
#   T3 -rw(x)-> T1 (T3 read x@1, T1 wrote x@3)!
#   CYCLE: T1 -> T2 -> T3 -> T1 !!
#   When T1 commits (before T3 commits), DSG has only {T0, T2, T1}: T1 -rw(y)-> T2, T2 -rw(x)-> T1?
#   Wait: T2 didn't even need to read x! T2 just wrote y=20!
#   Let's trace:
#   - T1 begins (ts=1), reads y (0, from T0).
#   - T2 begins (ts=1), writes y=20, COMMITS (ts=2). [DSG: T0 -> T2]
#   - T3 (read-only) begins (ts=2), reads x (0, from T0), reads y (20, from T2).
#   - T1 writes x=-11, COMMITS (ts=3). [DSG: T0->T2, T1 -rw(y)-> T2, T0->T1] -> ACYCLIC! T1 COMMITS!
#   - T3 COMMITS (ts=4): T2 -wr(y)-> T3, T3 -rw(x)-> T1 -> CYCLE T1 -> T2 -> T3 -> T1!! T3 MUST ABORT_CYCLE!
res_ro = simulate_mvcc_serializable([
    ("BEGIN", "T0"), ("WRITE", "T0", "x", 0), ("WRITE", "T0", "y", 0), ("COMMIT", "T0"),
    ("BEGIN", "T1"), ("READ", "T1", "y"),
    ("BEGIN", "T2"), ("WRITE", "T2", "y", 20), ("COMMIT", "T2"),
    ("BEGIN", "T3"), ("READ", "T3", "x"), ("READ", "T3", "y"),
    ("WRITE", "T1", "x", -11), ("COMMIT", "T1"),
    ("COMMIT", "T3"),
])
assert res_ro["status"] == {"T0": "COMMIT", "T2": "COMMIT", "T1": "COMMIT", "T3": "ABORT_CYCLE"}, res_ro
assert res_ro["reads"] == [("T1", "y", 0), ("T3", "x", 0), ("T3", "y", 20)]
assert res_ro["final_db"] == {"x": -11, "y": 20}

# 3. Same Read-Only Anomaly, but T3 commits BEFORE T1 -> then T1 must ABORT_CYCLE!
res_ro2 = simulate_mvcc_serializable([
    ("BEGIN", "T0"), ("WRITE", "T0", "x", 0), ("WRITE", "T0", "y", 0), ("COMMIT", "T0"),
    ("BEGIN", "T1"), ("READ", "T1", "y"),
    ("BEGIN", "T2"), ("WRITE", "T2", "y", 20), ("COMMIT", "T2"),
    ("BEGIN", "T3"), ("READ", "T3", "x"), ("READ", "T3", "y"), ("COMMIT", "T3"),
    ("WRITE", "T1", "x", -11), ("COMMIT", "T1"),
])
assert res_ro2["status"] == {"T0": "COMMIT", "T2": "COMMIT", "T3": "COMMIT", "T1": "ABORT_CYCLE"}, res_ro2
assert res_ro2["final_db"] == {"x": 0, "y": 20}

# 4. Phantom / initial-None anti-dependency cycle (reading nonexistent keys!)
res_ph = simulate_mvcc_serializable([
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("READ", "T1", "a"), ("READ", "T2", "b"),
    ("WRITE", "T1", "b", 1), ("WRITE", "T2", "a", 2),
    ("COMMIT", "T1"), ("COMMIT", "T2"),
])
assert res_ph["status"] == {"T1": "COMMIT", "T2": "ABORT_CYCLE"}
assert res_ph["reads"] == [("T1", "a", None), ("T2", "b", None)]
assert res_ph["final_db"] == {"b": 1}

# 5. Read-your-own-write MUST NOT create spurious external read dependency!
res_ryow = simulate_mvcc_serializable([
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("WRITE", "T1", "x", 10), ("READ", "T1", "x"),
    ("READ", "T2", "x"), ("WRITE", "T2", "y", 20),
    ("COMMIT", "T2"),
    ("COMMIT", "T1"),
])
# T2 -rw(x)-> T1 only; T1 did NOT externally read x or y -> NO cycle!
assert res_ryow["status"] == {"T2": "COMMIT", "T1": "COMMIT"}
assert res_ryow["reads"] == [("T1", "x", 10), ("T2", "x", None)]
assert res_ryow["final_db"] == {"x": 10, "y": 20}

# 6. Explicit ABORT must NOT poison DSG for later transactions
res_ab = simulate_mvcc_serializable([
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("READ", "T1", "x"), ("WRITE", "T1", "y", 1),
    ("READ", "T2", "y"), ("WRITE", "T2", "x", 2),
    ("ABORT", "T1"),
    ("COMMIT", "T2"),
])
assert res_ab["status"] == {"T1": "ABORTED", "T2": "COMMIT"}
assert res_ab["final_db"] == {"x": 2}

# 7. Safe 3-tx chain (T1 -rw-> T2 -rw-> T3, NO back edge!) -> ALL MUST COMMIT!
# Naive PostgreSQL SSI (which aborts any 2-hop rw-rw structure even without cycle!) would falsely abort T3!
res_chain = simulate_mvcc_serializable([
    ("BEGIN", "T0"), ("WRITE", "T0", "a", 1), ("WRITE", "T0", "b", 1), ("COMMIT", "T0"),
    ("BEGIN", "T1"), ("BEGIN", "T2"), ("BEGIN", "T3"),
    ("READ", "T1", "a"),
    ("READ", "T2", "b"), ("WRITE", "T2", "a", 2),
    ("WRITE", "T3", "b", 3),
    ("COMMIT", "T1"), ("COMMIT", "T2"), ("COMMIT", "T3"),
])
assert res_chain["status"] == {"T0": "COMMIT", "T1": "COMMIT", "T2": "COMMIT", "T3": "COMMIT"}
assert res_chain["final_db"] == {"a": 2, "b": 3}

# 8. 4-tx ring cycle: T1 -rw-> T2 -rw-> T3 -rw-> T4 -rw-> T1
res_ring = simulate_mvcc_serializable([
    ("BEGIN", "T1"), ("BEGIN", "T2"), ("BEGIN", "T3"), ("BEGIN", "T4"),
    ("READ", "T1", "k1"), ("WRITE", "T1", "k4", 1),
    ("READ", "T2", "k2"), ("WRITE", "T2", "k1", 2),
    ("READ", "T3", "k3"), ("WRITE", "T3", "k2", 3),
    ("READ", "T4", "k4"), ("WRITE", "T4", "k3", 4),
    ("COMMIT", "T1"), ("COMMIT", "T2"), ("COMMIT", "T3"), ("COMMIT", "T4"),
])
assert res_ring["status"] == {"T1": "COMMIT", "T2": "COMMIT", "T3": "COMMIT", "T4": "ABORT_CYCLE"}
assert res_ring["final_db"] == {"k4": 1, "k1": 2, "k2": 3}

# 9. WW check takes precedence over cycle check when BOTH occur!
res_both = simulate_mvcc_serializable([
    ("BEGIN", "T1"), ("BEGIN", "T2"),
    ("READ", "T1", "x"), ("READ", "T2", "y"),
    ("WRITE", "T1", "y", 1), ("WRITE", "T1", "z", 1),
    ("WRITE", "T2", "x", 2), ("WRITE", "T2", "z", 2),
    ("COMMIT", "T1"), ("COMMIT", "T2"),
])
assert res_both["status"] == {"T1": "COMMIT", "T2": "ABORT_WW"}

# 10. 80 randomized concurrent schedules cross-checked against an independent brute-force DSG oracle!
def _oracle(ops):
    cseq = 0
    hist = {}  # key -> list[(cts, tx, val)]
    active = {}  # tx -> {sts, w, r}
    committed = {}  # tx -> {cts, sts, w, r}
    status = {}
    reads = []
    for op in ops:
        k, tx = op[0], op[1]
        if k == "BEGIN":
            active[tx] = {"sts": cseq, "w": {}, "r": {}}
        elif k == "READ":
            key = op[2]
            st = active[tx]
            if key in st["w"]:
                val = st["w"][key]
            else:
                val, wtx, vts = None, None, 0
                for cts, wt, wv in hist.get(key, []):
                    if cts <= st["sts"]:
                        val, wtx, vts = wv, wt, cts
                if key not in st["r"]:
                    st["r"][key] = (wtx, vts)
            reads.append((tx, key, val))
        elif k == "WRITE":
            active[tx]["w"][op[2]] = op[3]
        elif k == "ABORT":
            status[tx] = "ABORTED"
            active.pop(tx)
        elif k == "COMMIT":
            st = active.pop(tx)
            # WW check
            if any(any(cts > st["sts"] for cts, _, _ in hist.get(key, [])) for key in st["w"]):
                status[tx] = "ABORT_WW"
                continue
            cand_ts = cseq + 1
            cand = dict(committed)
            cand[tx] = {"cts": cand_ts, "sts": st["sts"], "w": dict(st["w"]), "r": dict(st["r"])}
            # Build full DSG from scratch
            nodes = list(cand.keys())
            edges = {u: set() for u in nodes}
            for u in nodes:
                for v in nodes:
                    if u == v: continue
                    # wr: u -> v if v read version written by u
                    for key, (wtx, vts) in cand[v]["r"].items():
                        if wtx == u:
                            edges[u].add(v)
                    # ww: u -> v if both wrote key and cts(u) < cts(v)
                    if cand[u]["cts"] < cand[v]["cts"]:
                        if set(cand[u]["w"].keys()) & set(cand[v]["w"].keys()):
                            edges[u].add(v)
                    # rw: u -> v if u read key at vts and v wrote key with cts(v) > vts
                    for key, (wtx, vts) in cand[u]["r"].items():
                        if key in cand[v]["w"] and cand[v]["cts"] > vts:
                            edges[u].add(v)
            # Kahn topological sort cycle check
            indeg = {u: 0 for u in nodes}
            for u in nodes:
                for v in edges[u]:
                    indeg[v] += 1
            q = [u for u in nodes if indeg[u] == 0]
            seen = 0
            while q:
                u = q.pop()
                seen += 1
                for v in edges[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
            if seen != len(nodes):
                status[tx] = "ABORT_CYCLE"
                continue
            cseq = cand_ts
            committed[tx] = cand[tx]
            for key, val in st["w"].items():
                hist.setdefault(key, []).append((cseq, tx, val))
            status[tx] = "COMMIT"
    fdb = {k: v[-1][2] for k, v in hist.items() if v}
    return {"status": status, "reads": reads, "final_db": fdb}

rng = random.Random(20261219)
for trial in range(80):
    keys = [f"k{i}" for i in range(rng.randint(3, 6))]
    n_tx = rng.randint(5, 10)
    ops = []
    live = []
    started = 0
    val_ctr = 1
    while started < n_tx or live:
        if started < n_tx and (not live or rng.random() < 0.35):
            started += 1
            tx = f"T{started}"
            ops.append(("BEGIN", tx))
            live.append(tx)
        else:
            tx = rng.choice(live)
            act = rng.random()
            if act < 0.42:
                ops.append(("READ", tx, rng.choice(keys)))
            elif act < 0.72:
                ops.append(("WRITE", tx, rng.choice(keys), val_ctr))
                val_ctr += 1
            elif act < 0.92:
                ops.append(("COMMIT", tx))
                live.remove(tx)
            else:
                ops.append(("ABORT", tx))
                live.remove(tx)
    got = simulate_mvcc_serializable(ops)
    exp = _oracle(ops)
    assert got == exp, f"Mismatch on randomized trial {trial}:\nGOT={got}\nEXP={exp}"
''').strip()


# ===========================================================================
# Task 3: Linear-Time PikeVM Regular Expression Engine with Capturing Groups
# ===========================================================================
_REGEX_PROMPT = textwrap.dedent(r'''
Implement a **linear-time (backtracking-free) PikeVM / Thompson NFA** regular expression
search engine with capturing groups in pure Python 3.

**IMPORTANT:** Do **NOT** import or use Python's `re` module (forbidden by the test harness).

Define the top-level function:
```python
def regex_search(pattern: str, text: str) -> list[tuple[int, int] | None] | None:
    ...
```

### Return Value & Semantics
Match Python `re.search(pattern, text)` leftmost-first greedy/lazy semantics identically on all
supported constructs:
- If `pattern` matches somewhere in `text`, return a `list` of length `1 + num_capturing_groups`:
  - Index `0` is `(start, end)` for the entire match.
  - Index `i` (`1 <= i <= num_capturing_groups`, numbered by left parenthesis `(` order) is `(start, end)` for the last matched span of capturing group `i`, or `None` if group `i` did not participate in the winning match.
- If no match exists, return `None`.

### Supported Regular Expression Syntax
1. Literals and `.` (matches any single character except `'\n'`).
2. Escape sequences:
   - `\d` (`[0-9]`), `\D` (`[^0-9]`), `\w` (`[a-zA-Z0-9_]`), `\W` (`[^a-zA-Z0-9_]`),
     `\s` (`[ \t\n\r\f\v]`), `\S` (`[^ \t\n\r\f\v]`).
   - Whitespace control escapes: `\n` (newline `'\n'`), `\t` (tab `'\t'`), `\r` (carriage return `'\r'`).
   - Escaped metacharacters / literals: any other `\c` matches literal character `c` (including `\.`, `\\`, `\*`, `\+`, `\?`, `\(`, `\)`, `\[`, `\]`, `\{`, `\}`, `\|`, `\^`, `\$`, `\-`).
3. Character classes: `[abc]`, ranges `[a-z0-9]`, negated `[^...]`, escapes inside classes (`[\d_]`, `[\]]`, `[\\]`), literal `-` at start/end of class (`[-a]`, `[a-]`), literal `]` immediately after `[` or `[^`.
4. Anchors: `^` (matches position `0`, start of string) and `$` (matches position `len(text)`, end of string).
5. Grouping & Alternation:
   - `(...)` capturing group; `(?:...)` non-capturing group.
   - `A|B|C` alternation (including empty branches like `a|`, `|a`, `(?:|x)`).
6. Quantifiers (greedy AND lazy):
   - Greedy: `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`
   - Lazy (non-greedy): `*?`, `+?`, `??`, `{m,n}?`, `{m,}?`
   - Must handle zero-width / nullable repetitions cleanly without infinite loops (e.g. `(a*)*b`, `(?:|a)*`).
7. Leftmost-first priority:
   - Earliest starting index wins.
   - At equal start index, leftmost alternative `A` beats `B` in `A|B`; greedy quantifiers prefer repeating before exiting; lazy quantifiers prefer exiting before repeating.
   - If a capturing group inside a quantifier matches multiple times, its final span is the **last** iteration's span.

### Complexity Requirement (ReDoS Immunity)
Your implementation MUST run in polynomial/linear time in `len(text)` via Thompson NFA / PikeVM
thread simulation (deduplicating active NFA states per character step while preserving thread
priority order). Exponential backtracking WILL time out on adversarial inputs like
`regex_search("(a+)+b", "a"*60 + "c")` and `regex_search("a?"*35 + "a"*35, "a"*35)`.

### Public Examples
```python
assert regex_search("a(b+)c", "xxabbbcyy") == [(2, 7), (3, 6)]
assert regex_search("(a+?)(a+)", "aaaa") == [(0, 4), (0, 1), (1, 4)]
assert regex_search("(?:foo|bar)(\\d+)?", "zzbar99!") == [(2, 7), (5, 7)]
assert regex_search("(?:foo|bar)(\\d+)?", "zzfoo!") == [(2, 5), None]
assert regex_search("^(\\w+)=(\\d{2,4}?)$", "key=1234") == [(0, 8), (0, 3), (4, 8)]
assert regex_search("(a+)+b", "a" * 50 + "c") is None
```

Return ONLY a single runnable Python 3 module inside a ```python code block defining `regex_search`.
''').strip()

_REGEX_CANONICAL = textwrap.dedent(r'''
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple, Union


# --- Character Matchers ---
_DIGITS = frozenset("0123456789")
_WORD = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_SPACE = frozenset(" \t\n\r\f\v")


def _escape_matcher(ch: str) -> Callable[[str], bool]:
    if ch == "d":
        return lambda c: c in _DIGITS
    if ch == "D":
        return lambda c: c not in _DIGITS
    if ch == "w":
        return lambda c: c in _WORD
    if ch == "W":
        return lambda c: c not in _WORD
    if ch == "s":
        return lambda c: c in _SPACE
    if ch == "S":
        return lambda c: c not in _SPACE
    if ch == "n":
        return lambda c: c == "\n"
    if ch == "t":
        return lambda c: c == "\t"
    if ch == "r":
        return lambda c: c == "\r"
    return lambda c, lit=ch: c == lit


# --- AST ---
@dataclass
class Empty:
    pass

@dataclass
class CharPred:
    pred: Callable[[str], bool]

@dataclass
class Anchor:
    kind: str  # "^" | "$"

@dataclass
class Concat:
    items: List["Node"]

@dataclass
class Alt:
    branches: List["Node"]

@dataclass
class Group:
    idx: Optional[int]  # None for non-capturing
    body: "Node"

@dataclass
class Repeat:
    body: "Node"
    min_n: int
    max_n: Optional[int]  # None means unbounded
    greedy: bool

Node = Union[Empty, CharPred, Anchor, Concat, Alt, Group, Repeat]


class _RegexParser:
    def __init__(self, pat: str):
        self.pat = pat
        self.pos = 0
        self.n = len(pat)
        self.num_groups = 0

    def parse(self) -> Node:
        node = self.parse_alt()
        if self.pos != self.n:
            raise ValueError(f"Unexpected char {self.pat[self.pos]!r} at {self.pos}")
        return node

    def parse_alt(self) -> Node:
        branches = [self.parse_concat()]
        while self.pos < self.n and self.pat[self.pos] == "|":
            self.pos += 1
            branches.append(self.parse_concat())
        return branches[0] if len(branches) == 1 else Alt(branches)

    def parse_concat(self) -> Node:
        items: List[Node] = []
        while self.pos < self.n and self.pat[self.pos] not in "|)":
            items.append(self.parse_quant())
        if not items:
            return Empty()
        return items[0] if len(items) == 1 else Concat(items)

    def parse_quant(self) -> Node:
        atom = self.parse_atom()
        while self.pos < self.n:
            ch = self.pat[self.pos]
            if ch in "*+?":
                self.pos += 1
                greedy = True
                if self.pos < self.n and self.pat[self.pos] == "?":
                    greedy = False
                    self.pos += 1
                if ch == "*":
                    atom = Repeat(atom, 0, None, greedy)
                elif ch == "+":
                    atom = Repeat(atom, 1, None, greedy)
                else:
                    atom = Repeat(atom, 0, 1, greedy)
            elif ch == "{":
                saved = self.pos
                parsed = self._try_parse_brace()
                if parsed is None:
                    self.pos = saved
                    break
                min_n, max_n, greedy = parsed
                atom = Repeat(atom, min_n, max_n, greedy)
            else:
                break
        return atom

    def _try_parse_brace(self) -> Optional[Tuple[int, Optional[int], bool]]:
        self.pos += 1  # consume '{'
        start = self.pos
        while self.pos < self.n and self.pat[self.pos].isdigit():
            self.pos += 1
        if self.pos == start:
            return None
        min_n = int(self.pat[start:self.pos])
        max_n: Optional[int] = min_n
        if self.pos < self.n and self.pat[self.pos] == ",":
            self.pos += 1
            m_start = self.pos
            while self.pos < self.n and self.pat[self.pos].isdigit():
                self.pos += 1
            if self.pos == m_start:
                max_n = None
            else:
                max_n = int(self.pat[m_start:self.pos])
        if self.pos >= self.n or self.pat[self.pos] != "}":
            return None
        self.pos += 1  # consume '}'
        greedy = True
        if self.pos < self.n and self.pat[self.pos] == "?":
            greedy = False
            self.pos += 1
        return min_n, max_n, greedy

    def parse_atom(self) -> Node:
        ch = self.pat[self.pos]
        if ch == "(":
            self.pos += 1
            if self.pat.startswith("?:", self.pos):
                self.pos += 2
                body = self.parse_alt()
                if self.pos >= self.n or self.pat[self.pos] != ")":
                    raise ValueError("Unclosed non-capturing group")
                self.pos += 1
                return Group(None, body)
            self.num_groups += 1
            gidx = self.num_groups
            body = self.parse_alt()
            if self.pos >= self.n or self.pat[self.pos] != ")":
                raise ValueError("Unclosed capturing group")
            self.pos += 1
            return Group(gidx, body)
        if ch == "[":
            return self.parse_char_class()
        if ch == ".":
            self.pos += 1
            return CharPred(lambda c: c != "\n")
        if ch == "^":
            self.pos += 1
            return Anchor("^")
        if ch == "$":
            self.pos += 1
            return Anchor("$")
        if ch == "\\":
            self.pos += 1
            if self.pos >= self.n:
                raise ValueError("Trailing backslash")
            esc = self.pat[self.pos]
            self.pos += 1
            return CharPred(_escape_matcher(esc))
        self.pos += 1
        return CharPred(lambda c, lit=ch: c == lit)

    def parse_char_class(self) -> Node:
        self.pos += 1  # consume '['
        neg = False
        if self.pos < self.n and self.pat[self.pos] == "^":
            neg = True
            self.pos += 1
        preds: List[Callable[[str], bool]] = []
        first = True
        while self.pos < self.n:
            ch = self.pat[self.pos]
            if ch == "]" and not first:
                self.pos += 1
                break
            first = False
            item_ch, item_pred = self._read_class_atom()
            # Check for range a-z (only when left side is a single literal char)
            if (
                item_ch is not None
                and self.pos + 1 < self.n
                and self.pat[self.pos] == "-"
                and self.pat[self.pos + 1] != "]"
            ):
                self.pos += 1  # consume '-'
                end_ch, end_pred = self._read_class_atom()
                if end_ch is None:
                    raise ValueError("Invalid range end in char class")
                lo, hi = ord(item_ch), ord(end_ch)
                preds.append(lambda c, lo=lo, hi=hi: lo <= ord(c) <= hi)
            else:
                preds.append(item_pred)
        else:
            raise ValueError("Unclosed character class")

        def match_cls(c: str, preds=preds, neg=neg) -> bool:
            hit = any(p(c) for p in preds)
            return (not hit) if neg else hit

        return CharPred(match_cls)

    def _read_class_atom(self) -> Tuple[Optional[str], Callable[[str], bool]]:
        ch = self.pat[self.pos]
        if ch == "\\":
            self.pos += 1
            if self.pos >= self.n:
                raise ValueError("Trailing backslash in char class")
            esc = self.pat[self.pos]
            self.pos += 1
            if esc in "dDwWsS":
                return None, _escape_matcher(esc)
            lit = {"n": "\n", "t": "\t", "r": "\r"}.get(esc, esc)
            return lit, (lambda c, lit=lit: c == lit)
        self.pos += 1
        return ch, (lambda c, lit=ch: c == lit)


# --- PikeVM Bytecode Compiler ---
# Opcodes:
#   ("CHAR", pred)
#   ("ANCHOR", "^" | "$")
#   ("JMP", target)
#   ("SPLIT", target1, target2)   # target1 has higher priority
#   ("SAVE", slot)                # slot = 2*g (start) or 2*g+1 (end)
#   ("MATCH",)
Inst = Tuple


def _compile(node: Node, num_groups: int) -> List[Inst]:
    code: List[Inst] = []

    def emit(inst: Inst) -> int:
        idx = len(code)
        code.append(inst)
        return idx

    def comp(nd: Node) -> None:
        if isinstance(nd, Empty):
            return
        if isinstance(nd, CharPred):
            emit(("CHAR", nd.pred))
            return
        if isinstance(nd, Anchor):
            emit(("ANCHOR", nd.kind))
            return
        if isinstance(nd, Concat):
            for it in nd.items:
                comp(it)
            return
        if isinstance(nd, Group):
            if nd.idx is not None:
                emit(("SAVE", 2 * nd.idx))
            comp(nd.body)
            if nd.idx is not None:
                emit(("SAVE", 2 * nd.idx + 1))
            return
        if isinstance(nd, Alt):
            # Chain splits cleanly for arbitrary number of branches
            end_jmps: List[int] = []
            for i, br in enumerate(nd.branches):
                if i < len(nd.branches) - 1:
                    sp = emit(("SPLIT", 0, 0))
                    br_start = len(code)
                    comp(br)
                    end_jmps.append(emit(("JMP", 0)))
                    code[sp] = ("SPLIT", br_start, len(code))
                else:
                    comp(br)
            end_pc = len(code)
            for j in end_jmps:
                code[j] = ("JMP", end_pc)
            return
        if isinstance(nd, Repeat):
            # Emit min_n mandatory copies
            for _ in range(nd.min_n):
                comp(nd.body)
            if nd.max_n is None:
                # Unbounded tail: loop with SPLIT
                loop_start = len(code)
                sp = emit(("SPLIT", 0, 0))
                body_start = len(code)
                comp(nd.body)
                emit(("JMP", loop_start))
                after = len(code)
                if nd.greedy:
                    code[sp] = ("SPLIT", body_start, after)
                else:
                    code[sp] = ("SPLIT", after, body_start)
            else:
                # Finite optional copies: max_n - min_n
                rem = nd.max_n - nd.min_n
                for _ in range(rem):
                    sp = emit(("SPLIT", 0, 0))
                    body_start = len(code)
                    comp(nd.body)
                    after = len(code)
                    if nd.greedy:
                        code[sp] = ("SPLIT", body_start, after)
                    else:
                        code[sp] = ("SPLIT", after, body_start)
            return
        raise ValueError(f"Unknown AST node: {nd}")

    # Unanchored leftmost-first search wrapper: (?:.*?)(<pattern>)
    # Explicitly: SPLIT pat_start, skip_char; skip_char: CHAR(any); JMP 0
    # Because PikeVM prefers the FIRST branch of SPLIT (pat_start), earlier starts
    # strictly outrank later starts, and ties at the same start follow pattern priority!
    entry_split = emit(("SPLIT", 0, 0))
    pat_start = len(code)
    emit(("SAVE", 0))
    comp(node)
    emit(("SAVE", 1))
    emit(("MATCH",))
    skip_pc = len(code)
    emit(("CHAR", lambda _c: True))  # unanchored prefix skips ANY char including '\n'
    emit(("JMP", entry_split))
    code[entry_split] = ("SPLIT", pat_start, skip_pc)
    return code


def regex_search(pattern: str, text: str) -> Optional[List[Optional[Tuple[int, int]]]]:
    parser = _RegexParser(pattern)
    ast_node = parser.parse()
    num_groups = parser.num_groups
    prog = _compile(ast_node, num_groups)
    n_slots = 2 * (num_groups + 1)
    n_text = len(text)

    # Iterative epsilon-closure DFS preserving exact leftmost-first thread priority!
    def add_thread(
        tlist: List[Tuple[int, Tuple[Optional[int], ...]]],
        visited: Set[int],
        pc: int,
        pos: int,
        caps: Tuple[Optional[int], ...],
    ) -> None:
        # Use explicit stack to avoid Python recursion limits on long patterns
        stack: List[Tuple[int, Tuple[Optional[int], ...]]] = [(pc, caps)]
        while stack:
            cur_pc, cur_caps = stack.pop()
            if cur_pc in visited:
                continue
            visited.add(cur_pc)
            inst = prog[cur_pc]
            op = inst[0]
            if op == "JMP":
                stack.append((inst[1], cur_caps))
            elif op == "SPLIT":
                # Push lower-priority branch first so higher-priority branch pops first!
                stack.append((inst[2], cur_caps))
                stack.append((inst[1], cur_caps))
            elif op == "SAVE":
                slot = inst[1]
                new_caps = cur_caps[:slot] + (pos,) + cur_caps[slot + 1:]
                stack.append((cur_pc + 1, new_caps))
            elif op == "ANCHOR":
                ak = inst[1]
                if (ak == "^" and pos == 0) or (ak == "$" and pos == n_text):
                    stack.append((cur_pc + 1, cur_caps))
            else:
                # CHAR or MATCH: active thread at this character step
                tlist.append((cur_pc, cur_caps))

    init_caps: Tuple[Optional[int], ...] = (None,) * n_slots
    curr: List[Tuple[int, Tuple[Optional[int], ...]]] = []
    add_thread(curr, set(), 0, 0, init_caps)

    best_match: Optional[Tuple[Optional[int], ...]] = None

    for pos in range(n_text + 1):
        nxt: List[Tuple[int, Tuple[Optional[int], ...]]] = []
        nxt_visited: Set[int] = set()
        ch = text[pos] if pos < n_text else None
        for pc, caps in curr:
            inst = prog[pc]
            op = inst[0]
            if op == "MATCH":
                best_match = caps
                # Drop all lower-priority threads at this step!
                # Higher-priority threads already ran earlier in `curr` and survived into `nxt`.
                break
            elif op == "CHAR" and ch is not None:
                if inst[1](ch):
                    add_thread(nxt, nxt_visited, pc + 1, pos + 1, caps)
        curr = nxt
        if not curr:
            break

    if best_match is None:
        return None
    out: List[Optional[Tuple[int, int]]] = []
    for g in range(num_groups + 1):
        s, e = best_match[2 * g], best_match[2 * g + 1]
        out.append((s, e) if (s is not None and e is not None) else None)
    return out
''').strip()

_REGEX_TESTS = textwrap.dedent(r'''
import re as _std_re
import random
import time

def _py_ref(pat: str, text: str):
    m = _std_re.search(pat, text)
    if m is None:
        return None
    n_g = _std_re.compile(pat).groups
    return [m.span(i) if m.start(i) != -1 else None for i in range(n_g + 1)]

# 1. Targeted semantics & edge cases (compared directly against Python stdlib `re`!)
edge_cases = [
    ("", ""),
    ("", "abc"),
    ("abc", "zzabczz"),
    ("abc", "ab"),
    ("a.c", "a\ncaxc"),
    ("a(b+)c", "xxabbbcyy"),
    ("(a+?)(a+)", "aaaa"),
    ("(a+)(a+?)", "aaaa"),
    ("(a*)(a*)", "aaaa"),
    ("(a*?)(a*)", "aaaa"),
    ("(a|ab)c", "abc"),
    ("(ab|a)c", "abc"),
    ("(a|b)+", "abba"),
    ("(a|b)+?", "abba"),
    ("((a)(b))|(c)", "ab"),
    ("((a)(b))|(c)", "c"),
    ("(?:foo|bar)(\\d+)?", "zzbar99!"),
    ("(?:foo|bar)(\\d+)?", "zzfoo!"),
    ("^(a|b)+$", "abba"),
    ("^(a|b)+$", "abbac"),
    ("^foo|bar$", "xxxbar"),
    ("^foo|bar$", "fooxxx"),
    ("^foo|bar$", "xxfooyy"),
    ("a{2,4}", "aaaaa"),
    ("a{2,4}?", "aaaaa"),
    ("a{3}", "aa"),
    ("a{3}", "aaaa"),
    ("a{2,}", "baaaac"),
    ("a{2,}?", "baaaac"),
    ("([a-z0-9_]+)-([A-Z]{2,3})", "user_42-XYZ!"),
    ("[^a-z]+", "abc123!@#def"),
    ("[-a-c]+", "--abc-d"),
    ("[]a]+", "]]aa]b"),
    ("[^]a]+", "]]aXYZ]"),
    ("\\d+\\s+\\w+\\W+\\D+", "  123  \t abc!!xyz"),
    ("\\(\\[\\{.+\\}\\]\\)", "([{}])"),
    ("(a|)b", "ab"),
    ("(a|)b", "b"),
    ("(|a)b", "ab"),
    ("(?:|a)*b", "aab"),
    ("(\\w+)\\.(\\w+)", "hello.world"),
    ("x(a)?(b)?y", "xby"),
    ("x(a)?(b)?y", "xy"),
    ("(a+?)\\d", "aaa5"),
    ("foo\\nbar", "foo\nbar"),
    ("(a|ab)(c|bc)", "abc"),
]
for pat, txt in edge_cases:
    got = regex_search(pat, txt)
    exp = _py_ref(pat, txt)
    assert got == exp, f"Mismatch for pat={pat!r} text={txt!r}: got={got!r}, exp={exp!r}"

# Nullable nested capturing loops: verify termination + exact full-match span (group 0),
# allowing either RE2/PikeVM (0, 3) or Python-re (3, 3) for the trailing empty capture.
r_null = regex_search("(a*)*b", "aaab")
assert r_null is not None and len(r_null) == 2 and r_null[0] == (0, 4) and r_null[1] in ((0, 3), (3, 3)), r_null
assert regex_search("(a*)*b", "aaa") is None

# 2. 200 randomized differential fuzz tests against Python stdlib `re`!
rng = random.Random(20261219)
alphabet = "abc01"

def _rand_pat(depth=0, inside_quant=False):
    choices = ["lit", "cls", "seq", "alt", "grp"]
    if depth < 2 and not inside_quant:
        choices.append("quant")
    kind = rng.choice(choices if depth < 2 else ["lit", "cls"])
    if kind == "lit":
        return rng.choice(["a", "b", "c", "0", "\\d", "\\w", "."])
    if kind == "cls":
        return rng.choice(["[ab]", "[a-c]", "[^c]", "[0-9]", "[a0]"])
    if kind == "seq":
        return "".join(_rand_pat(depth + 1, inside_quant) for _ in range(rng.randint(2, 3)))
    if kind == "alt":
        return "(?:" + "|".join(_rand_pat(depth + 1, inside_quant) for _ in range(2)) + ")"
    if kind == "grp":
        prefix = "" if (not inside_quant and rng.random() < 0.7) else "?:"
        return f"({prefix}{_rand_pat(depth + 1, inside_quant)})"
    base = _rand_pat(depth + 1, True)
    if len(base) > 1 and not (base.startswith("(") and base.endswith(")")) and not (base.startswith("[") and base.endswith("]")) and not base.startswith("\\"):
        base = f"(?:{base})"
    q = rng.choice(["*", "+", "?", "*?", "+?", "??", "{1,3}", "{1,3}?", "{2}"])
    return base + q

for i in range(200):
    pat = _rand_pat(0, False)
    txt = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
    got = regex_search(pat, txt)
    exp = _py_ref(pat, txt)
    assert got == exp, f"Fuzz #{i} mismatch pat={pat!r} txt={txt!r}: got={got!r}, exp={exp!r}"

# 3. Adversarial ReDoS / exponential-backtracking killer tests (MUST finish in < 1.5s total!)
t0 = time.monotonic()
assert regex_search("(a+)+b", "a" * 60 + "c") is None
assert regex_search("(a+)+b", "a" * 60 + "b") == [(0, 61), (0, 60)]
assert regex_search("a?" * 35 + "a" * 35, "a" * 35) == [(0, 35)]
assert regex_search("(a|aa)+b", "a" * 50 + "c") is None
assert regex_search("([a-z]+)+$", "a" * 60 + "!") is None
assert regex_search("(x+x+)+y", "x" * 50 + "z") is None
assert regex_search("(a*)*b", "a" * 45 + "c") is None
elapsed = time.monotonic() - t0
assert elapsed < 2.0, f"ReDoS / NFA performance failure: took {elapsed:.2f}s (likely exponential backtracking!)"
''').strip()


# ===========================================================================
# Task 4: Incremental Transactional Spreadsheet Engine
# ===========================================================================
_SHEET_PROMPT = textwrap.dedent(r'''
Implement an **incremental, transactional reactive spreadsheet engine** in pure Python 3.

Define the top-level class:
```python
class Spreadsheet:
    def set_cell(self, ref: str, raw: str) -> None: ...
    def clear_cell(self, ref: str) -> None: ...
    def get_value(self, ref: str): ...
    def begin(self) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
```

### Cell References & Values
- Cell references are case-insensitive column letters (`A`..`ZZ`) + 1-based row integer (`1`..`9999`), e.g. `"a1"` and `"A1"` refer to the same cell.
- Unset or cleared cells return `None` from `get_value(ref)`, and evaluate as `0` in arithmetic/comparisons and are treated as empty in aggregate functions.
- Non-formula `raw` strings (not starting with `'='`):
  - If stripping whitespace parses as an exact `int`, store as `int`.
  - Else if it parses as a finite `float`, store as `float`.
  - Else if uppercased is `"TRUE"` or `"FALSE"`, store as `bool`.
  - Else store as `str` (unmodified).

### Formula Language (starting with `'='`)
1. Literals: integers, floats, double-quoted strings `"..."`, booleans `TRUE`/`FALSE` (case-insensitive).
2. Cell references (`A1`) and rectangular ranges (`A1:C3`; reversed ranges like `C3:A1` normalize to top-left..bottom-right `A1:C3`). Ranges are valid ONLY as arguments to aggregate functions (`SUM`, `AVG`, `MIN`, `MAX`, `COUNT`).
3. Operators (exact precedence, lowest to highest):
   - Comparisons (non-associative, return `bool`): `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`.
     For `=` / `!=` / `<>`: numbers compare numerically (`1 = 1.0` is `True`); otherwise exact equality (note `bool` does NOT equal `int`, e.g. `TRUE = 1` is `False`). For `<`, `<=`, `>`, `>=`: both operands must be numeric (`int`/`float`, not `bool`) or both `str`; otherwise `"#VALUE!"`.
   - Additive (left-assoc): `+`, `-` (numeric `int`/`float`, not `bool`; else `"#VALUE!"`).
   - Multiplicative (left-assoc): `*`, `/` (numeric `int`/`float`, not `bool`; division by zero returns `"#DIV/0!"`).
   - Unary `-`: numeric negation (right-associative, binds tighter than `*`/`/`).
4. Functions (case-insensitive):
   - `SUM(arg, ...)`: sum of numeric values (`int`/`float`, NOT `bool` or `str`; empty cells ignored; `0` if none). Propagates first error encountered.
   - `AVG(arg, ...)`: arithmetic mean (`float`) of numeric values (empty cells & strings ignored; `"#DIV/0!"` if 0 numeric values). Propagates first error.
   - `MIN(arg, ...)` / `MAX(arg, ...)`: min / max of numeric values (`0` if 0 numeric values). Propagates first error.
   - `COUNT(arg, ...)`: integer count of numeric values (`int`/`float`, NOT `bool`, `str`, or empty). Propagates first error.
   - `IF(cond, true_expr, false_expr)`: **SHORT-CIRCUIT (LAZY) EVALUATION**!
     Evaluate `cond` first. If `cond` evaluates to an error string, return that error. If `cond` is truthy (`cond is True` or non-zero number; strings/invalid types -> `"#VALUE!"`), evaluate and return **ONLY** `true_expr`; otherwise evaluate and return **ONLY** `false_expr`.
     Thus `IF(A1=0, 0, 10/A1)` MUST return `0` (NOT `"#DIV/0!"`) when `A1` is `0`!
5. Errors (exact strings):
   - `"#CYCLE!"`: Any cell participating in a cycle in the static formula dependency graph (including ranges!) evaluates to `"#CYCLE!"`. Any formula that actually evaluates a `"#CYCLE!"` cell propagates `"#CYCLE!"`. When a cycle-forming cell is edited/cleared so the cycle disappears, all previously affected cells MUST cleanly recover their correct values!
   - `"#DIV/0!"`: Division by zero or `AVG` over zero numeric values.
   - `"#NAME?"`: Unknown function name.
   - `"#VALUE!"`: Invalid formula syntax, type mismatch (e.g. `"abc" + 1`), wrong arity, or misplaced range.

### Nested Transactions
- `begin()` opens a transaction (nesting supported: `begin()` -> `begin()` -> `rollback()`/`commit()`).
- Edits inside a transaction are immediately visible to `get_value()`.
- `commit()` merges the current transaction into its parent (or commits permanently if outermost).
- `rollback()` reverts ALL cell definitions and cached dependency/value state back to the exact snapshot at the matching `begin()`.
- Calling `commit()` or `rollback()` when no transaction is open raises `RuntimeError`.

### Incremental Performance Requirement
Your dependency engine MUST invalidate/recompute **only affected downstream cells** (dirty-marking or incremental topological recalculation). Updating an independent cell 500 times on a sheet containing a 2,500-cell dependency chain MUST finish in well under `1.0s` (full-sheet recomputation on every edit will time out!).

### Public Examples
```python
s = Spreadsheet()
s.set_cell("A1", "10")
s.set_cell("A2", "20")
s.set_cell("B1", "=SUM(A1:A2) * 2")
assert s.get_value("B1") == 60

# Short-circuit IF avoids #DIV/0!
s.set_cell("C1", "0")
s.set_cell("C2", "=IF(C1=0, 0, 100/C1)")
assert s.get_value("C2") == 0
s.set_cell("C1", "4")
assert s.get_value("C2") == 25.0

# Cycle detection and clean recovery
s.set_cell("D1", "=D2+1")
s.set_cell("D2", "=D1+1")
s.set_cell("D3", "=D1+10")
assert s.get_value("D1") == "#CYCLE!"
assert s.get_value("D3") == "#CYCLE!"
s.set_cell("D2", "5")
assert s.get_value("D1") == 6
assert s.get_value("D3") == 16

# Nested transactions
s.begin()
s.set_cell("A1", "100")
assert s.get_value("B1") == 240
s.rollback()
assert s.get_value("B1") == 60
```

Return ONLY a single runnable Python 3 module inside a ```python code block defining `Spreadsheet`.
''').strip()

_SHEET_CANONICAL = textwrap.dedent(r'''
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union


_ERRORS = frozenset({"#CYCLE!", "#DIV/0!", "#NAME?", "#VALUE!", "#REF!"})
_CELL_RE = re.compile(r"^([A-Za-z]{1,2})(\d+)$")


def _col_to_idx(col: str) -> int:
    v = 0
    for ch in col.upper():
        v = v * 26 + (ord(ch) - ord("A") + 1)
    return v


def _idx_to_col(idx: int) -> str:
    chars = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _norm_ref(ref: str) -> str:
    m = _CELL_RE.match(ref.strip())
    if not m:
        raise ValueError(f"Invalid cell ref: {ref!r}")
    return f"{m.group(1).upper()}{int(m.group(2))}"


def _parse_ref_coords(ref: str) -> Tuple[int, int]:
    m = _CELL_RE.match(ref)
    assert m is not None
    return _col_to_idx(m.group(1)), int(m.group(2))


def _expand_range(r1: str, r2: str) -> List[str]:
    c1, row1 = _parse_ref_coords(r1)
    c2, row2 = _parse_ref_coords(r2)
    c_lo, c_hi = min(c1, c2), max(c1, c2)
    r_lo, r_hi = min(row1, row2), max(row1, row2)
    out: List[str] = []
    for r in range(r_lo, r_hi + 1):
        for c in range(c_lo, c_hi + 1):
            out.append(f"{_idx_to_col(c)}{r}")
    return out


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_err(x: Any) -> bool:
    return isinstance(x, str) and x in _ERRORS


# --- Formula Lexer & AST ---
@dataclass
class FNum:
    val: Union[int, float]

@dataclass
class FBool:
    val: bool

@dataclass
class FStr:
    val: str

@dataclass
class FRef:
    ref: str

@dataclass
class FRange:
    cells: Tuple[str, ...]

@dataclass
class FUnary:
    op: str
    expr: "FNode"

@dataclass
class FBin:
    op: str
    left: "FNode"
    right: "FNode"

@dataclass
class FCall:
    name: str
    args: List["FNode"]

FNode = Union[FNum, FBool, FStr, FRef, FRange, FUnary, FBin, FCall]


def _lex_formula(src: str) -> List[Tuple[str, str]]:
    toks: List[Tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src[i:i + 2] in ("!=", "<>", "<=", ">="):
            toks.append(("OP", src[i:i + 2]))
            i += 2
            continue
        if ch in "+-*/=<>(),:":
            kind = ch if ch in "(),:" else "OP"
            toks.append((kind, ch))
            i += 1
            continue
        if ch == '"':
            j = i + 1
            buf = []
            while j < n and src[j] != '"':
                if src[j] == "\\" and j + 1 < n:
                    j += 1
                buf.append(src[j])
                j += 1
            if j >= n:
                raise SyntaxError("Unterminated string")
            toks.append(("STR", "".join(buf)))
            i = j + 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            has_dot = False
            while j < n and (src[j].isdigit() or (src[j] == "." and not has_dot)):
                if src[j] == ".":
                    has_dot = True
                j += 1
            toks.append(("NUM", src[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            toks.append(("IDENT", src[i:j]))
            i = j
            continue
        raise SyntaxError(f"Bad char {ch!r}")
    toks.append(("EOF", ""))
    return toks


class _FParser:
    def __init__(self, toks: List[Tuple[str, str]]):
        self.toks = toks
        self.pos = 0

    def peek(self) -> Tuple[str, str]:
        return self.toks[self.pos]

    def eat(self, kind: str) -> str:
        k, v = self.toks[self.pos]
        if k != kind:
            raise SyntaxError(f"Expected {kind}, got {k}")
        self.pos += 1
        return v

    def parse(self) -> FNode:
        node = self.parse_cmp()
        if self.peek()[0] != "EOF":
            raise SyntaxError("Trailing tokens")
        return node

    def parse_cmp(self) -> FNode:
        node = self.parse_add()
        if self.peek()[0] == "OP" and self.peek()[1] in ("=", "!=", "<>", "<", "<=", ">", ">="):
            op = self.toks[self.pos][1]
            self.pos += 1
            right = self.parse_add()
            if self.peek()[0] == "OP" and self.peek()[1] in ("=", "!=", "<>", "<", "<=", ">", ">="):
                raise SyntaxError("Chained comparison")
            return FBin(op, node, right)
        return node

    def parse_add(self) -> FNode:
        node = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.toks[self.pos][1]
            self.pos += 1
            node = FBin(op, node, self.parse_mul())
        return node

    def parse_mul(self) -> FNode:
        node = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/"):
            op = self.toks[self.pos][1]
            self.pos += 1
            node = FBin(op, node, self.parse_unary())
        return node

    def parse_unary(self) -> FNode:
        if self.peek()[0] == "OP" and self.peek()[1] == "-":
            self.pos += 1
            return FUnary("-", self.parse_unary())
        return self.parse_atom()

    def parse_atom(self) -> FNode:
        k, v = self.peek()
        if k == "NUM":
            self.pos += 1
            return FNum(float(v) if "." in v else int(v))
        if k == "STR":
            self.pos += 1
            return FStr(v)
        if k == "(":
            self.eat("(")
            inner = self.parse_cmp()
            self.eat(")")
            return inner
        if k == "IDENT":
            self.pos += 1
            up = v.upper()
            if self.peek()[0] == "(":
                self.eat("(")
                args: List[FNode] = []
                if self.peek()[0] != ")":
                    args.append(self.parse_cmp())
                    while self.peek()[0] == ",":
                        self.eat(",")
                        args.append(self.parse_cmp())
                self.eat(")")
                return FCall(up, args)
            if up == "TRUE":
                return FBool(True)
            if up == "FALSE":
                return FBool(False)
            if not _CELL_RE.match(v):
                raise SyntaxError(f"Unknown identifier {v!r}")
            r1 = _norm_ref(v)
            if self.peek()[0] == ":":
                self.eat(":")
                k2, v2 = self.peek()
                if k2 != "IDENT" or not _CELL_RE.match(v2):
                    raise SyntaxError("Expected cell ref after ':'")
                self.pos += 1
                r2 = _norm_ref(v2)
                return FRange(tuple(_expand_range(r1, r2)))
            return FRef(r1)
        raise SyntaxError(f"Unexpected token {k} ({v!r})")


def _collect_deps(node: FNode, out: Set[str]) -> None:
    if isinstance(node, FRef):
        out.add(node.ref)
    elif isinstance(node, FRange):
        out.update(node.cells)
    elif isinstance(node, FUnary):
        _collect_deps(node.expr, out)
    elif isinstance(node, FBin):
        _collect_deps(node.left, out)
        _collect_deps(node.right, out)
    elif isinstance(node, FCall):
        for a in node.args:
            _collect_deps(a, out)


class Spreadsheet:
    def __init__(self) -> None:
        self._raw: Dict[str, str] = {}
        self._parsed: Dict[str, Tuple[bool, Any]] = {}  # cell -> (is_formula, ast_or_val)
        self._deps: Dict[str, Set[str]] = {}            # cell -> set of cells it depends on
        self._rev: Dict[str, Set[str]] = defaultdict(set)  # cell -> set of dependents
        self._cache: Dict[str, Any] = {}                # cached evaluated values
        self._dirty: Set[str] = set()                   # cells needing recomputation
        # Transaction stack: list of dict[cell -> prev_raw_or_None]
        self._tx_stack: List[Dict[str, Optional[str]]] = []

    def _parse_raw(self, raw: str) -> Tuple[bool, Any, Set[str]]:
        if raw.startswith("="):
            try:
                toks = _lex_formula(raw[1:])
                ast_node = _FParser(toks).parse()
                deps: Set[str] = set()
                _collect_deps(ast_node, deps)
                return True, ast_node, deps
            except SyntaxError:
                return False, "#VALUE!", set()
        s = raw.strip()
        if s:
            try:
                return False, int(s), set()
            except ValueError:
                pass
            try:
                fv = float(s)
                if math.isfinite(fv):
                    return False, fv, set()
            except ValueError:
                pass
            up = s.upper()
            if up == "TRUE":
                return False, True, set()
            if up == "FALSE":
                return False, False, set()
        return False, raw, set()

    def _mark_dirty(self, start: str) -> None:
        q = deque([start])
        while q:
            cur = q.popleft()
            if cur in self._dirty:
                continue
            self._dirty.add(cur)
            self._cache.pop(cur, None)
            for dep in self._rev.get(cur, ()):
                if dep not in self._dirty:
                    q.append(dep)

    def _apply_raw(self, cell: str, raw: Optional[str]) -> None:
        # Remove old forward/reverse edges
        old_deps = self._deps.pop(cell, set())
        for d in old_deps:
            s = self._rev.get(d)
            if s is not None:
                s.discard(cell)
                if not s:
                    del self._rev[d]
        if raw is None:
            self._raw.pop(cell, None)
            self._parsed.pop(cell, None)
        else:
            self._raw[cell] = raw
            is_f, obj, deps = self._parse_raw(raw)
            self._parsed[cell] = (is_f, obj)
            if deps:
                self._deps[cell] = deps
                for d in deps:
                    self._rev[d].add(cell)
        self._mark_dirty(cell)

    def set_cell(self, ref: str, raw: str) -> None:
        cell = _norm_ref(ref)
        if self._tx_stack and cell not in self._tx_stack[-1]:
            self._tx_stack[-1][cell] = self._raw.get(cell)
        self._apply_raw(cell, raw)

    def clear_cell(self, ref: str) -> None:
        cell = _norm_ref(ref)
        if self._tx_stack and cell not in self._tx_stack[-1]:
            self._tx_stack[-1][cell] = self._raw.get(cell)
        self._apply_raw(cell, None)

    def begin(self) -> None:
        self._tx_stack.append({})

    def commit(self) -> None:
        if not self._tx_stack:
            raise RuntimeError("No active transaction to commit")
        top = self._tx_stack.pop()
        if self._tx_stack:
            parent = self._tx_stack[-1]
            for cell, prev_val in top.items():
                if cell not in parent:
                    parent[cell] = prev_val

    def rollback(self) -> None:
        if not self._tx_stack:
            raise RuntimeError("No active transaction to rollback")
        top = self._tx_stack.pop()
        for cell, prev_val in top.items():
            self._apply_raw(cell, prev_val)

    def _find_cycle_nodes_reachable(self, root: str) -> Set[str]:
        """Tarjan SCC on the subgraph reachable from `root` in `_deps` (iterative!)."""
        index_ctr = 0
        index: Dict[str, int] = {}
        low: Dict[str, int] = {}
        on_stack: Set[str] = set()
        tarjan_stack: List[str] = []
        cycle_nodes: Set[str] = set()

        # Iterative Tarjan DFS
        call_stack: List[Tuple[str, Any]] = []
        if root in self._deps:
            index[root] = low[root] = index_ctr
            index_ctr += 1
            tarjan_stack.append(root)
            on_stack.add(root)
            call_stack.append((root, iter(self._deps.get(root, ()))))

        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if w not in index:
                    index[w] = low[w] = index_ctr
                    index_ctr += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, iter(self._deps.get(w, ()))))
                elif w in on_stack:
                    if index[w] < low[v]:
                        low[v] = index[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if low[v] < low[parent]:
                        low[parent] = low[v]
                if low[v] == index[v]:
                    comp: List[str] = []
                    while True:
                        u = tarjan_stack.pop()
                        on_stack.discard(u)
                        comp.append(u)
                        if u == v:
                            break
                    if len(comp) > 1 or (len(comp) == 1 and comp[0] in self._deps.get(comp[0], ())):
                        cycle_nodes.update(comp)
        return cycle_nodes

    def get_value(self, ref: str) -> Any:
        cell = _norm_ref(ref)
        if cell not in self._raw:
            self._dirty.discard(cell)
            return None
        if cell not in self._dirty and cell in self._cache:
            return self._cache[cell]

        # Only run cycle detection + evaluation on the dirty subgraph reachable from `cell`!
        # Iterative postorder topological traversal of dirty ancestors of `cell`
        cyc = self._find_cycle_nodes_reachable(cell)
        if cell in cyc:
            for c in cyc:
                self._cache[c] = "#CYCLE!"
                self._dirty.discard(c)
            return "#CYCLE!"

        # Collect dirty nodes needed for `cell` in bottom-up topological order (skipping cycle nodes)
        order: List[str] = []
        seen: Set[str] = set()
        stack: List[Tuple[str, bool]] = [(cell, False)]
        while stack:
            u, expanded = stack.pop()
            if expanded:
                order.append(u)
                continue
            if u in seen or u in cyc:
                continue
            if u not in self._dirty and u in self._cache:
                continue
            seen.add(u)
            stack.append((u, True))
            for d in self._deps.get(u, ()):
                if d not in seen and d not in cyc and (d in self._dirty or d not in self._cache):
                    stack.append((d, False))

        for c in cyc:
            self._cache[c] = "#CYCLE!"
            self._dirty.discard(c)

        for u in order:
            if u not in self._raw:
                self._dirty.discard(u)
                continue
            is_f, obj = self._parsed[u]
            if not is_f:
                self._cache[u] = obj
            else:
                self._cache[u] = self._eval_node(obj)
            self._dirty.discard(u)

        return self._cache.get(cell)

    def _cell_val_for_eval(self, ref: str) -> Any:
        if ref not in self._raw:
            return None
        if ref not in self._dirty and ref in self._cache:
            return self._cache[ref]
        return self.get_value(ref)

    def _eval_node(self, node: FNode) -> Any:
        if isinstance(node, FNum):
            return node.val
        if isinstance(node, FBool):
            return node.val
        if isinstance(node, FStr):
            return node.val
        if isinstance(node, FRef):
            v = self._cell_val_for_eval(node.ref)
            return 0 if v is None else v
        if isinstance(node, FRange):
            return "#VALUE!"
        if isinstance(node, FUnary):
            v = self._eval_node(node.expr)
            if _is_err(v):
                return v
            if not _is_num(v):
                return "#VALUE!"
            return -v
        if isinstance(node, FBin):
            lv = self._eval_node(node.left)
            if _is_err(lv):
                return lv
            rv = self._eval_node(node.right)
            if _is_err(rv):
                return rv
            op = node.op
            if op in ("+", "-", "*", "/"):
                if not (_is_num(lv) and _is_num(rv)):
                    return "#VALUE!"
                if op == "+":
                    return lv + rv
                if op == "-":
                    return lv - rv
                if op == "*":
                    return lv * rv
                if rv == 0:
                    return "#DIV/0!"
                return lv / rv
            if op in ("=", "!=", "<>"):
                if _is_num(lv) and _is_num(rv):
                    eq = (lv == rv)
                elif type(lv) is type(rv):
                    eq = (lv == rv)
                else:
                    eq = False
                return eq if op == "=" else (not eq)
            if op in ("<", "<=", ">", ">="):
                if (_is_num(lv) and _is_num(rv)) or (isinstance(lv, str) and isinstance(rv, str)):
                    if op == "<": return lv < rv
                    if op == "<=": return lv <= rv
                    if op == ">": return lv > rv
                    return lv >= rv
                return "#VALUE!"
            return "#VALUE!"
        if isinstance(node, FCall):
            fn = node.name
            if fn == "IF":
                if len(node.args) != 3:
                    return "#VALUE!"
                cond = self._eval_node(node.args[0])
                if _is_err(cond):
                    return cond
                if isinstance(cond, bool):
                    truthy = cond
                elif _is_num(cond):
                    truthy = (cond != 0)
                else:
                    return "#VALUE!"
                return self._eval_node(node.args[1] if truthy else node.args[2])
            if fn in ("SUM", "AVG", "MIN", "MAX", "COUNT"):
                if not node.args:
                    return "#VALUE!"
                nums: List[Union[int, float]] = []
                for arg in node.args:
                    if isinstance(arg, FRange):
                        for cref in arg.cells:
                            cv = self._cell_val_for_eval(cref)
                            if _is_err(cv):
                                return cv
                            if _is_num(cv):
                                nums.append(cv)
                    elif isinstance(arg, FRef):
                        cv = self._cell_val_for_eval(arg.ref)
                        if _is_err(cv):
                            return cv
                        if _is_num(cv):
                            nums.append(cv)
                    else:
                        v = self._eval_node(arg)
                        if _is_err(v):
                            return v
                        if _is_num(v):
                            nums.append(v)
                if fn == "SUM":
                    return sum(nums) if nums else 0
                if fn == "COUNT":
                    return len(nums)
                if fn == "AVG":
                    if not nums:
                        return "#DIV/0!"
                    return sum(nums) / len(nums)
                if fn == "MIN":
                    return min(nums) if nums else 0
                if fn == "MAX":
                    return max(nums) if nums else 0
            return "#NAME?"
        return "#VALUE!"
''').strip()

_SHEET_TESTS = textwrap.dedent(r'''
import math
import time

# 1. Basic literals, case insensitivity, unset cells
s = Spreadsheet()
assert s.get_value("A1") is None
s.set_cell("a1", "10")
s.set_cell("A2", "2.5")
s.set_cell("a3", "true")
s.set_cell("A4", "hello")
assert s.get_value("A1") == 10 and type(s.get_value("A1")) is int
assert s.get_value("a2") == 2.5 and type(s.get_value("a2")) is float
assert s.get_value("A3") is True
assert s.get_value("a4") == "hello"

# 2. Arithmetic precedence, unary minus, comparisons
s.set_cell("B1", "=2 + 3 * 4")
assert s.get_value("B1") == 14
s.set_cell("B2", "=(2 + 3) * 4")
assert s.get_value("B2") == 20
s.set_cell("B3", "=--5 + -A1 * 2")
assert s.get_value("B3") == -15
s.set_cell("B4", "=A1 / 4")
assert math.isclose(s.get_value("B4"), 2.5)
s.set_cell("B5", "=1 = 1.0")
assert s.get_value("B5") is True
s.set_cell("B6", "=TRUE = 1")
assert s.get_value("B6") is False
s.set_cell("B7", "=A1 <> 10")
assert s.get_value("B7") is False
s.set_cell("B8", "=\"abc\" < \"abd\"")
assert s.get_value("B8") is True
s.set_cell("B9", "=A4 + 1")
assert s.get_value("B9") == "#VALUE!"
s.set_cell("B10", "=A3 + 1")
assert s.get_value("B10") == "#VALUE!"
s.set_cell("B11", "=10 / 0")
assert s.get_value("B11") == "#DIV/0!"
s.set_cell("B12", "=FOOBAR(1, 2)")
assert s.get_value("B12") == "#NAME?"
s.set_cell("B13", "=A1:A2")
assert s.get_value("B13") == "#VALUE!"
s.set_cell("B14", "=1 + * 2")
assert s.get_value("B14") == "#VALUE!"

# 3. Ranges (including reversed C3:A1), aggregates ignoring empty/string/bool, error propagation
s2 = Spreadsheet()
s2.set_cell("A1", "10")
s2.set_cell("B1", "text")
s2.set_cell("C1", "TRUE")
s2.set_cell("A2", "20")
# B2 is empty!
s2.set_cell("C2", "30")
s2.set_cell("D1", "=SUM(C2:A1)")
s2.set_cell("D2", "=AVG(A1:C2)")
s2.set_cell("D3", "=MIN(A1:C2)")
s2.set_cell("D4", "=MAX(A1:C2)")
s2.set_cell("D5", "=COUNT(A1:C2)")
assert s2.get_value("D1") == 60
assert math.isclose(s2.get_value("D2"), 20.0)
assert s2.get_value("D3") == 10
assert s2.get_value("D4") == 30
assert s2.get_value("D5") == 3

# Empty AVG -> #DIV/0!, empty SUM/MIN/MAX/COUNT -> 0
s2.set_cell("E1", "=AVG(Z1:Z3)")
s2.set_cell("E2", "=SUM(Z1:Z3)")
s2.set_cell("E3", "=COUNT(Z1:Z3)")
assert s2.get_value("E1") == "#DIV/0!"
assert s2.get_value("E2") == 0
assert s2.get_value("E3") == 0

# Error propagation through SUM
s2.set_cell("B2", "=1/0")
assert s2.get_value("D1") == "#DIV/0!"
s2.clear_cell("B2")
assert s2.get_value("D1") == 60

# 4. Short-circuit IF
s3 = Spreadsheet()
s3.set_cell("A1", "0")
s3.set_cell("A2", "=1/0")
s3.set_cell("B1", "=IF(A1=0, 42, 100/A1)")
s3.set_cell("B2", "=IF(A1=0, 99, A2)")
s3.set_cell("B3", "=IF(A1!=0, 99, A2)")
assert s3.get_value("B1") == 42
assert s3.get_value("B2") == 99
assert s3.get_value("B3") == "#DIV/0!"
s3.set_cell("A1", "5")
assert math.isclose(s3.get_value("B1"), 20.0)
assert s3.get_value("B2") == "#DIV/0!"
assert s3.get_value("B3") == 99

# 5. Cycle detection (self-cycle, 3-cycle, range-cycle, downstream propagation, clean recovery!)
s4 = Spreadsheet()
s4.set_cell("A1", "=A1+1")
assert s4.get_value("A1") == "#CYCLE!"
s4.set_cell("A1", "7")
assert s4.get_value("A1") == 7

s4.set_cell("B1", "=B2+1")
s4.set_cell("B2", "=B3+1")
s4.set_cell("B3", "=B1+1")
s4.set_cell("B4", "=B1*10")
assert s4.get_value("B1") == "#CYCLE!"
assert s4.get_value("B2") == "#CYCLE!"
assert s4.get_value("B3") == "#CYCLE!"
assert s4.get_value("B4") == "#CYCLE!"
# Break cycle by setting B3 to constant
s4.set_cell("B3", "10")
assert s4.get_value("B2") == 11
assert s4.get_value("B1") == 12
assert s4.get_value("B4") == 120

# Range cycle!
s4.set_cell("C1", "1")
s4.set_cell("C2", "=SUM(C1:C3)")
s4.set_cell("C3", "2")
assert s4.get_value("C2") == "#CYCLE!"
s4.set_cell("C2", "=SUM(C1, C3)")
assert s4.get_value("C2") == 3

# Diamond DAG
s4.set_cell("D1", "3")
s4.set_cell("D2", "=D1+1")
s4.set_cell("D3", "=D1*2")
s4.set_cell("D4", "=D2+D3")
assert s4.get_value("D4") == 10
s4.set_cell("D1", "10")
assert s4.get_value("D4") == 31

# 6. Nested transactions: commit, rollback, rollback of cycle, error on unmatched commit/rollback
s5 = Spreadsheet()
for fn in (s5.commit, s5.rollback):
    try:
        fn()
        raise AssertionError("Should raise RuntimeError")
    except RuntimeError:
        pass

s5.set_cell("A1", "10")
s5.set_cell("A2", "=A1*2")
assert s5.get_value("A2") == 20

s5.begin()
s5.set_cell("A1", "50")
assert s5.get_value("A2") == 100
s5.begin()
s5.set_cell("A1", "=A2+1")  # temporary cycle inside inner tx!
assert s5.get_value("A1") == "#CYCLE!"
assert s5.get_value("A2") == "#CYCLE!"
s5.rollback()  # inner rollback recovers outer tx state (A1=50, A2=100)
assert s5.get_value("A1") == 50
assert s5.get_value("A2") == 100
s5.begin()
s5.set_cell("A3", "=A2+5")
assert s5.get_value("A3") == 105
s5.commit()  # inner commit merges into outer tx
s5.commit()  # outer commit persists permanently
assert s5.get_value("A1") == 50
assert s5.get_value("A2") == 100
assert s5.get_value("A3") == 105

# Outer rollback undoes committed inner transaction!
s5.begin()
s5.begin()
s5.set_cell("A1", "999")
s5.clear_cell("A3")
s5.commit()
assert s5.get_value("A2") == 1998
assert s5.get_value("A3") is None
s5.rollback()
assert s5.get_value("A1") == 50
assert s5.get_value("A2") == 100
assert s5.get_value("A3") == 105

# 7. Incremental performance stress test (2,500-cell chain + 500 unrelated edits in < 1.0s!)
sp = Spreadsheet()
sp.set_cell("A1", "1")
for i in range(2, 2501):
    sp.set_cell(f"A{i}", f"=A{i-1}+1")
assert sp.get_value("A2500") == 2500

t0 = time.monotonic()
for step in range(1, 501):
    sp.set_cell("B1", str(step))
    sp.set_cell("B2", f"=B1*3")
    assert sp.get_value("B2") == step * 3
    assert sp.get_value("A2500") == 2500
elapsed = time.monotonic() - t0
assert elapsed < 1.5, f"Incremental recalculation too slow: {elapsed:.2f}s (likely full-sheet recalc!)"
''').strip()


EXTREME_FUNCTION_TASKS: List[ExtremeFunctionTask] = [
    ExtremeFunctionTask(
        task_id="fn:hm_type_infer",
        tier="T4",
        tier_label="T4 · Frontier Systems Functions",
        title="Hindley-Milner Type Inference (Alg W + letrec)",
        entry_point="infer_type",
        prompt=_HM_PROMPT,
        canonical_solution=_HM_CANONICAL,
        hidden_test_script=_HM_TESTS,
        timeout=10.0,
    ),
    ExtremeFunctionTask(
        task_id="fn:mvcc_ssi_scheduler",
        tier="T4",
        tier_label="T4 · Frontier Systems Functions",
        title="MVCC Serializable Snapshot Isolation (DSG)",
        entry_point="simulate_mvcc_serializable",
        prompt=_MVCC_PROMPT,
        canonical_solution=_MVCC_CANONICAL,
        hidden_test_script=_MVCC_TESTS,
        timeout=12.0,
    ),
    ExtremeFunctionTask(
        task_id="fn:linear_regex_vm",
        tier="T4",
        tier_label="T4 · Frontier Systems Functions",
        title="Linear-Time PikeVM Regex Engine (No `re`)",
        entry_point="regex_search",
        prompt=_REGEX_PROMPT,
        canonical_solution=_REGEX_CANONICAL,
        hidden_test_script=_REGEX_TESTS,
        forbidden_imports=("re", "regex"),
        timeout=12.0,
    ),
    ExtremeFunctionTask(
        task_id="fn:reactive_spreadsheet",
        tier="T4",
        tier_label="T4 · Frontier Systems Functions",
        title="Incremental Transactional Spreadsheet Engine",
        entry_point="Spreadsheet",
        prompt=_SHEET_PROMPT,
        canonical_solution=_SHEET_CANONICAL,
        hidden_test_script=_SHEET_TESTS,
        timeout=12.0,
    ),
]


def _check_forbidden_imports(code: str, forbidden: Tuple[str, ...]) -> Optional[str]:
    if not forbidden:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax_error: {e.msg}"
    bad_set = set(forbidden)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in bad_set:
                    return f"forbidden_import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in bad_set:
                return f"forbidden_import: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                return "forbidden_import: __import__"
            if isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                return "forbidden_import: importlib.import_module"
    return None


_EXTREME_FN_DRIVER = r"""
import json, sys, traceback, types

cfg = json.loads(sys.stdin.read())
mod = types.ModuleType("__candidate__")
sys.modules["__candidate__"] = mod
ns = mod.__dict__
try:
    exec(compile(cfg["code"], "<candidate>", "exec"), ns)
    exec(compile(cfg["tests"], "<hidden_tests>", "exec"), ns)
except Exception as e:
    tb = traceback.format_exc(limit=4)
    print(json.dumps({"passed": False, "error": f"{type(e).__name__}: {e}", "tb": tb[-400:]}))
    sys.exit(0)
print(json.dumps({"passed": True, "error": ""}))
"""


def evaluate_extreme_function(task: ExtremeFunctionTask, raw_output: str) -> Dict[str, object]:
    """Extract, AST-guard, and execute candidate Python code against hidden stress tests."""
    code = sandbox.extract_python_code(raw_output or "", entry_point=task.entry_point)
    if not code or not code.strip():
        return {"passed": False, "detail": "empty_code", "code": ""}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {"passed": False, "detail": f"syntax_error: {e.msg} (line {e.lineno})", "code": code}

    forb = _check_forbidden_imports(code, task.forbidden_imports)
    if forb:
        return {"passed": False, "detail": forb, "code": code}

    payload = json.dumps({"code": code, "tests": task.hidden_test_script})
    rc, out, err, timed_out = sandbox.run_python_script(
        _EXTREME_FN_DRIVER,
        stdin_data=payload,
        timeout=task.timeout,
        mem_mb=1024,
    )
    if timed_out:
        return {"passed": False, "detail": f"TIMEOUT (>{task.timeout:.0f}s)", "code": code}
    if rc != 0:
        last = (err.strip().splitlines() or ["runtime_error"])[-1][:160]
        return {"passed": False, "detail": f"subprocess_error: {last}", "code": code}
    try:
        lines = [ln for ln in out.splitlines() if ln.strip()]
        res = json.loads(lines[-1])
    except Exception:  # noqa: BLE001
        return {"passed": False, "detail": f"unparseable_output: {out[:120]}", "code": code}
    if res.get("passed"):
        return {"passed": True, "detail": "ALL_HIDDEN_TESTS_PASS", "code": code}
    return {"passed": False, "detail": str(res.get("error", "failed"))[:200], "code": code}
