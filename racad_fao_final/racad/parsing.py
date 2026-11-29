from __future__ import annotations

import json
import re
from typing import Any, Optional

from racad.schema import (
    EXTRUDE_END,
    EXTRUDE_OPS,
    FACE_END,
    LOOP_END,
    SKETCH_END,
    Arc,
    CADSequence,
    Circle,
    Curve,
    Extrusion,
    Face,
    Line,
    Loop,
    Sketch,
    Step,
)

#实现从模型提取+对提取内容解析 解析成CAD对象或者文本 还有评价文本提取

_CURVE_ARITY = {"line": 2, "arc": 4, "circle": 8}
_TOOL_TAG = "<tool_call>"
_SEQUENCE_TAG = "<sequence>"
_SEQUENCE_END = "</sequence>"
_CRITIQUE_TAG = "<critique>"

#通用标签内容提取
def _extract_tag(text: str, tag: str) -> str:
    start_tag = f"<{tag}>"
    end_tag = f"</{tag}>"
    start = text.find(start_tag)
    if start < 0:
        return ""
    end = text.find(end_tag, start + len(start_tag))
    if end < 0:
        return ""
    return text[start + len(start_tag) : end].strip()

#括号配对抠 JSON
def _extract_json_object(text: str, start: int) -> Optional[dict[str, Any]]:
    begin = text.find("{", start)
    if begin < 0:
        return None

    depth = 0
    in_string = False
    escaped = False

    for i in range(begin, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[begin : i + 1])
                except json.JSONDecodeError:
                    return None
    return None

#文本切 token`line,2,19 <curve_end>` → `["line", "2", "19", "<curve_end>"]`
def _tokenize(text: str) -> list[str]:
    # Keep delimiters as separate tokens, then make commas separators.
    text = re.sub(r"(<[^>]+>)", r" \1 ", text)
    text = text.replace(",", " ")
    return [tok for tok in text.split() if tok]


def _read_ints(tokens: list[str], start: int, count: int) -> tuple[list[int], int]:
    if start + count > len(tokens):
        raise ValueError(
            f"expected {count} integers at token {start}, got end of input"
        )
    values: list[int] = []
    for offset in range(count):
        raw = tokens[start + offset]
        try:
            values.append(int(raw))
        except ValueError as exc:
            raise ValueError(
                f"expected integer at token {start + offset}, got {raw!r}"
            ) from exc
    return values, start + count


def _expect(tokens: list[str], index: int, expected: str) -> int:
    if index >= len(tokens):
        raise ValueError(f"expected {expected!r}, got end of input")
    if tokens[index] != expected:
        raise ValueError(f"expected {expected!r}, got {tokens[index]!r}")
    return index + 1


def _parse_curve(command: str, values: list[int]) -> Curve:
    if command == "line":
        return Line(x0=values[0], y0=values[1])
    if command == "arc":
        return Arc(x0=values[0], y0=values[1], x1=values[2], y1=values[3])
    if command == "circle":
        return Circle(
            x0=values[0],
            y0=values[1],
            x1=values[2],
            y1=values[3],
            x2=values[4],
            y2=values[5],
            x3=values[6],
            y3=values[7],
        )
    raise ValueError(f"unknown curve command: {command!r}")

#从文本提取出CADSequence对象
def parse_sequence_text(
    text: str,
    require_extrusion: bool = True,
) -> CADSequence:
    """Parse the exact sequence format used by the paper.

    Example:
        line,2,19 <curve_end> line,2,43 <curve_end> ...
        <loop_end> ... <face_end> <sketch_end>
        add,31,39,31,31,31,1,0,0,0,1,0,0,0,1,23,48,38 <extrude_end>
    """
    tokens = _tokenize(text)
    if not tokens:
        raise ValueError("empty CAD sequence")

    i = 0
    steps: list[Step] = []
    curves: list[Curve] = []
    loops: list[Loop] = []
    faces: list[Face] = []
    pending_sketch: Optional[Sketch] = None
    has_solid = False

    while i < len(tokens):
        tok = tokens[i]

        if tok in _CURVE_ARITY:
            if pending_sketch is not None:
                raise ValueError(
                    "a sketch must be followed by an extrusion before new curves"
                )

            arity = _CURVE_ARITY[tok]
            values, i = _read_ints(tokens, i + 1, arity)
            curves.append(_parse_curve(tok, values))
            i = _expect(tokens, i, "<curve_end>")

        elif tok == LOOP_END:
            if not curves:
                raise ValueError("<loop_end> without curves")
            loops.append(Loop(curves))
            curves = []
            i += 1

        elif tok == FACE_END:
            if curves:
                raise ValueError("<face_end> while a loop is still open")
            if not loops:
                raise ValueError("<face_end> without loops")
            faces.append(Face(loops))
            loops = []
            i += 1

        elif tok == SKETCH_END:
            if curves or loops:
                raise ValueError("<sketch_end> while a loop or face is still open")
            if not faces:
                raise ValueError("<sketch_end> without faces")
            if pending_sketch is not None:
                raise ValueError("previous sketch has no extrusion")
            pending_sketch = Sketch(faces)
            faces = []
            i += 1

        elif tok in EXTRUDE_OPS:
            if pending_sketch is None:
                raise ValueError("extrusion without a preceding sketch")
            values, i = _read_ints(tokens, i + 1, 17)
            i = _expect(tokens, i, EXTRUDE_END)

            extrusion = Extrusion(
                operation=tok,
                ext_v=(values[0], values[1]),
                ext_t=(values[2], values[3], values[4]),
                ext_r=tuple(values[5:14]),
                scale_quan=values[14],
                offset_quan=(values[15], values[16]),
            )
            if tok in {"cut", "intersect"} and not has_solid:
                raise ValueError(f"{tok} before any add operation")
            if tok == "add":
                has_solid = True
            steps.append(Step(sketch=pending_sketch, extrusion=extrusion))
            pending_sketch = None

        else:
            raise ValueError(f"unexpected token at {i}: {tok!r}")

    if curves or loops or faces:
        raise ValueError("unterminated loop, face, or sketch at end of sequence")

    if pending_sketch is not None:
        steps.append(Step(sketch=pending_sketch, extrusion=None))

    sequence = CADSequence(steps=steps)
    sequence.validate(require_extrusion=require_extrusion)
    return sequence

"""Extract the CAD sequence string from a model response."""
def extract_sequence_text(text: str) -> Optional[str]:

    if not text:
        return None

    # 1. Hermes tool call: arguments.sequence
    search_from = 0
    found: Optional[str] = None
    while True:
        tag_start = text.find(_TOOL_TAG, search_from)
        if tag_start < 0:
            break

        obj = _extract_json_object(text, tag_start + len(_TOOL_TAG))
        if isinstance(obj, dict):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict) and isinstance(args.get("sequence"), str):
                found = args["sequence"]
        search_from = tag_start + len(_TOOL_TAG)

    if found:
        return found

    # 2. <sequence> ... </sequence>
    start = text.find(_SEQUENCE_TAG)
    if start >= 0:
        end = text.find(_SEQUENCE_END, start + len(_SEQUENCE_TAG))
        if end > start:
            return text[start + len(_SEQUENCE_TAG) : end].strip()

    # 3. Fallback: raw sequence text
    match = re.search(r"(?:line|arc|circle)\s*,\s*\d", text)
    if match:
        end = text.rfind(EXTRUDE_END)
        if end >= match.start():
            return text[match.start() : end + len(EXTRUDE_END)].strip()

    return None

#提取评价文本 给重写用
def extract_critique(text: str) -> dict[str, Any]:
    """Parse the paper's <think>/<result> critique format.
    """
    think = _extract_tag(text, "think")
    result = _extract_tag(text, "result")

    if result:
        accepted = "THE CODE IS CORRECT" in result.upper()
        return {
            "decision": "accept" if accepted else "revise",
            "reason": think or ("critique accepted" if accepted else "issues found"),
            "suggestions": "" if accepted else result,
        }
