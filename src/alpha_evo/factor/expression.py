from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterator


@dataclass(frozen=True)
class ExpressionError(ValueError):
    error_type: str
    position: int
    message: str

    def __str__(self) -> str:
        return f"{self.error_type} at position {self.position}: {self.message}"

    def as_dict(self) -> dict[str, object]:
        return {"error_type": self.error_type, "position": self.position, "message": self.message}


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    position: int


@dataclass(frozen=True)
class Node:
    kind: str
    value: str | float
    children: tuple["Node", ...] = ()
    position: int = 0

    def serialize(self) -> str:
        if self.kind == "number":
            return f"{float(self.value):g}"
        if self.kind == "field":
            return f"${self.value}"
        if self.kind == "unary":
            return f"({self.value}{self.children[0].serialize()})"
        if self.kind == "binary":
            return f"({self.children[0].serialize()}{self.value}{self.children[1].serialize()})"
        return f"{self.value}({','.join(child.serialize() for child in self.children)})"

    def walk(self) -> Iterator["Node"]:
        yield self
        for child in self.children:
            yield from child.walk()

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "value": self.value, "children": [child.to_dict() for child in self.children]}


TOKEN_RE = re.compile(
    r"(?P<SPACE>\s+)|(?P<NUMBER>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|"
    r"(?P<FIELD>\$[A-Za-z_][A-Za-z0-9_.]*)|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)|"
    r"(?P<OP>>=|<=|==|!=|[+\-*/^><(),])"
)


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    cursor = 0
    while cursor < len(text):
        match = TOKEN_RE.match(text, cursor)
        if not match:
            raise ExpressionError("invalid_token", cursor, f"Unexpected character {text[cursor]!r}")
        kind, value = match.lastgroup, match.group()
        if kind != "SPACE":
            tokens.append(Token(kind or "", value, cursor))
        cursor = match.end()
    tokens.append(Token("EOF", "", len(text)))
    return tokens


class Parser:
    PRECEDENCE = {">": 1, "<": 1, ">=": 1, "<=": 1, "==": 1, "!=": 1, "+": 2, "-": 2, "*": 3, "/": 3, "^": 4}

    def __init__(self, text: str) -> None:
        self.tokens = tokenize(text)
        self.index = 0

    @property
    def current(self) -> Token:
        return self.tokens[self.index]

    def take(self, value: str | None = None) -> Token:
        token = self.current
        if value is not None and token.value != value:
            raise ExpressionError("unexpected_token", token.position, f"Expected {value!r}, got {token.value!r}")
        self.index += 1
        return token

    def parse(self) -> Node:
        node = self.expression()
        if self.current.kind != "EOF":
            raise ExpressionError("trailing_input", self.current.position, f"Unexpected token {self.current.value!r}")
        return node

    def expression(self, min_precedence: int = 0) -> Node:
        left = self.primary()
        while self.current.kind == "OP" and self.current.value in self.PRECEDENCE:
            operator = self.current
            precedence = self.PRECEDENCE[operator.value]
            if precedence < min_precedence:
                break
            self.take()
            right = self.expression(precedence + (0 if operator.value == "^" else 1))
            left = Node("binary", operator.value, (left, right), operator.position)
        return left

    def primary(self) -> Node:
        token = self.current
        if token.value in {"+", "-"}:
            self.take()
            return Node("unary", token.value, (self.primary(),), token.position)
        if token.kind == "NUMBER":
            self.take()
            return Node("number", float(token.value), position=token.position)
        if token.kind == "FIELD":
            self.take()
            return Node("field", token.value[1:], position=token.position)
        if token.kind == "IDENT":
            name = self.take().value.upper()
            self.take("(")
            arguments: list[Node] = []
            if self.current.value != ")":
                while True:
                    arguments.append(self.expression())
                    if self.current.value != ",":
                        break
                    self.take(",")
            self.take(")")
            return Node("call", name, tuple(arguments), token.position)
        if token.value == "(":
            self.take("(")
            node = self.expression()
            self.take(")")
            return node
        raise ExpressionError("unexpected_token", token.position, f"Expected number, field, function or '('; got {token.value!r}")


def parse_expression(text: str) -> Node:
    if not text.strip():
        raise ExpressionError("empty_expression", 0, "Expression cannot be empty")
    return Parser(text).parse()

