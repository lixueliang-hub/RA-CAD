from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Literal, Union


QMIN = 0
QMAX = 63
GEOM_EPS = 1e-6

CURVE_END = "<curve_end>"
LOOP_END = "<loop_end>"
FACE_END = "<face_end>"
SKETCH_END = "<sketch_end>"
EXTRUDE_END = "<extrude_end>"

EXTRUDE_OPS = {"add", "cut", "intersect"}

#两个校验工具函数
def check_q(value: int, name: str = "value") -> int:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not (QMIN <= value <= QMAX):
        raise ValueError(f"{name}={value} is outside [{QMIN}, {QMAX}]")
    return value


def check_q_tuple(values: Iterable[int], size: int, name: str) -> tuple[int, ...]:
    out = tuple(values)
    if len(out) != size:
        raise ValueError(f"{name} must contain {size} values, got {len(out)}")
    return tuple(check_q(v, name) for v in out)



@dataclass(frozen=True)
class Line:
    """line, x0, y0.
    The endpoint is implicitly the start point of the next curve.
    """

    x0: int
    y0: int
    kind: Literal["line"] = "line"

    def __post_init__(self) -> None:
        check_q(self.x0, "line.x0")
        check_q(self.y0, "line.y0")


@dataclass(frozen=True)
class Arc:
    """arc, x0, y0, x1, y1.

    (x0, y0) is the start point; (x1, y1) is an intermediate control point.
    The endpoint is implicitly the start point of the next curve.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    kind: Literal["arc"] = "arc"

    def __post_init__(self) -> None:
        check_q(self.x0, "arc.x0")
        check_q(self.y0, "arc.y0")
        check_q(self.x1, "arc.x1")
        check_q(self.y1, "arc.y1")


@dataclass(frozen=True)
class Circle:
    """circle, x0, y0, x1, y1, x2, y2, x3, y3.

    Four quantized points on the circle.  The first point is the start point.
    A circle is a closed curve and must be the only curve in its loop.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    x2: int
    y2: int
    x3: int
    y3: int
    kind: Literal["circle"] = "circle"

    def __post_init__(self) -> None:
        for name in ("x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"):
            check_q(getattr(self, name), f"circle.{name}")


Curve = Union[Line, Arc, Circle]


def curve_start(curve: Curve) -> tuple[int, int]:
    if isinstance(curve, Line):
        return curve.x0, curve.y0
    if isinstance(curve, Arc):
        return curve.x0, curve.y0
    return curve.x0, curve.y0


def curve_control_points(curve: Curve) -> list[tuple[int, int]]:
    if isinstance(curve, Line):
        return []
    if isinstance(curve, Arc):
        return [(curve.x1, curve.y1)]
    return [
        (curve.x1, curve.y1),
        (curve.x2, curve.y2),
        (curve.x3, curve.y3),
    ]


def curve_text(curve: Curve) -> str:
    if isinstance(curve, Line):
        return f"line,{curve.x0},{curve.y0}"
    if isinstance(curve, Arc):
        return f"arc,{curve.x0},{curve.y0},{curve.x1},{curve.y1}"
    return (
        f"circle,{curve.x0},{curve.y0},{curve.x1},{curve.y1},"
        f"{curve.x2},{curve.y2},{curve.x3},{curve.y3}"
    )


def curve_tokens(curve: Curve) -> list[str]:
    """Token strings used by the sequence-level F1 reward."""
    if isinstance(curve, Line):
        return [f"line,{curve.x0},{curve.y0}"]
    if isinstance(curve, Arc):
        return [f"arc,{curve.x0},{curve.y0},{curve.x1},{curve.y1}"]
    return [
        "circle,"
        f"{curve.x0},{curve.y0},{curve.x1},{curve.y1},"
        f"{curve.x2},{curve.y2},{curve.x3},{curve.y3}"
    ]


@dataclass
class Loop:
    """A loop is a sequence of curves terminated by <loop_end>."""

    curves: list[Curve]

    def __post_init__(self) -> None:
        if not self.curves:
            raise ValueError("loop must contain at least one curve")
        if any(isinstance(c, Circle) for c in self.curves):
            if len(self.curves) != 1:
                raise ValueError("a circle must be the only curve in its loop")
            return
        if len(self.curves) < 2:
            raise ValueError("a non-circle loop needs at least two curves")
        starts = [curve_start(c) for c in self.curves]
        for index, start in enumerate(starts):
            end = starts[(index + 1) % len(starts)]
            if start == end:
                raise ValueError(f"zero-length curve at loop index {index}")

        for index, (curve, end) in enumerate(zip(self.curves, self.endpoints())):
            if not isinstance(curve, Arc):
                continue

            # 先把量化坐标反量化到连续平面坐标
            x0 = dequantize(curve.x0)
            y0 = dequantize(curve.y0)
            x1 = dequantize(curve.x1)
            y1 = dequantize(curve.y1)
            ex = dequantize(end[0])
            ey = dequantize(end[1])

            # 控制点 - 起点、终点 - 起点
            v1x = x1 - x0
            v1y = y1 - y0
            v2x = ex - x0
            v2y = ey - y0

            cross = v1x * v2y - v1y * v2x
            if abs(cross) <= GEOM_EPS:
                raise ValueError(f"arc is collinear at loop index {index}")

    def start_points(self) -> list[tuple[int, int]]:
        return [curve_start(c) for c in self.curves]

    def endpoints(self) -> list[tuple[int, int]]:
        """Implicit endpoints: next curve start, or loop start for the last curve."""
        starts = self.start_points()
        if len(starts) == 1 and isinstance(self.curves[0], Circle):
            return [starts[0]]
        return starts[1:] + [starts[0]]

    def is_closed(self) -> bool:
        # Closure is implicit by construction; this method is for validation.
        return len(self.curves) > 0

    def text(self) -> str:
        parts: list[str] = []
        for curve in self.curves:
            parts.append(curve_text(curve))
            parts.append(CURVE_END)
        parts.append(LOOP_END)
        return " ".join(parts)

    def tokens(self) -> list[str]:
        out: list[str] = []
        for curve in self.curves:
            out.extend(curve_tokens(curve))
        return out


@dataclass
class Face:
    """A face contains one outer loop followed by zero or more hole loops."""

    loops: list[Loop]

    def __post_init__(self) -> None:
        if not self.loops:
            raise ValueError("face must contain at least one loop")

    def text(self) -> str:
        parts = [loop.text() for loop in self.loops]
        parts.append(FACE_END)
        return " ".join(parts)


@dataclass
class Sketch:
    """A sketch contains one or more faces."""

    faces: list[Face]

    def __post_init__(self) -> None:
        if not self.faces:
            raise ValueError("sketch must contain at least one face")

    def text(self) -> str:
        parts = [face.text() for face in self.faces]
        parts.append(SKETCH_END)
        return " ".join(parts)

    def tokens(self) -> list[str]:
        out: list[str] = []
        for face in self.faces:
            for loop in face.loops:
                out.extend(loop.tokens())
        return out


@dataclass(frozen=True)
class Extrusion:
    """Extrusion operation followed by 17 quantized parameters."""

    operation: Literal["add", "cut", "intersect"]
    ext_v: tuple[int, int]
    ext_t: tuple[int, int, int]
    ext_r: tuple[int, int, int, int, int, int, int, int, int]
    scale_quan: int
    offset_quan: tuple[int, int]

    def __post_init__(self) -> None:
        if self.operation not in EXTRUDE_OPS:
            raise ValueError(f"unknown extrusion operation: {self.operation}")
        check_q_tuple(self.ext_v, 2, "ext_v")
        check_q_tuple(self.ext_t, 3, "ext_t")
        check_q_tuple(self.ext_r, 9, "ext_r")
        check_q(self.scale_quan, "scale_quan")
        check_q_tuple(self.offset_quan, 2, "offset_quan")

    def parameters(self) -> tuple[int, ...]:
        return (
            *self.ext_v,
            *self.ext_t,
            *self.ext_r,
            self.scale_quan,
            *self.offset_quan,
        )

    def text(self) -> str:
        values = ",".join(str(v) for v in self.parameters())
        return f"{self.operation},{values} {EXTRUDE_END}"


@dataclass
class Step:
    sketch: Sketch
    extrusion: Extrusion | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sketch, Sketch):
            raise TypeError("step.sketch must be a Sketch")

    def text(self) -> str:
        if self.extrusion is None:
            return self.sketch.text()
        return f"{self.sketch.text()} {self.extrusion.text()}"

    def type_counts(self) -> dict[str, int]:
        counts = {"line": 0, "arc": 0, "circle": 0}
        for face in self.sketch.faces:
            for loop in face.loops:
                for curve in loop.curves:
                    counts[curve.kind] += 1
        return counts

#返回整个CAD序列的文本+每个序列的图元个数
@dataclass
class CADSequence:
    """The complete parametric CAD sequence.

    Each step is a sketch followed by its extrusion operation.
    """

    steps: list[Step] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("CAD sequence must contain at least one step")

    def validate(self, require_extrusion: bool = True) -> None:
        for index, step in enumerate(self.steps):
            if not isinstance(step, Step):
                raise TypeError(f"step {index} is not a Step")
            if require_extrusion and step.extrusion is None:
                raise ValueError(f"step {index} has no extrusion")
            if step.extrusion is not None:
                step.extrusion.__post_init__()

    def text(self) -> str:
        return " ".join(step.text() for step in self.steps)

    #def tokens(self) -> list[str]:
        out: list[str] = []
        for step in self.steps:
            out.extend(step.sketch.tokens())
        return out

    def curve_count(self) -> dict[str, int]:
        counts = {"line": 0, "arc": 0, "circle": 0}
        for step in self.steps:
            for face in step.sketch.faces:
                for loop in face.loops:
                    for curve in loop.curves:
                        counts[curve.kind] += 1
        return counts

#数出**面数、环数、曲线数、步骤数、token 总数，返回一个统计字典。
    def stats(self) -> dict[str, int]:
        faces = 0
        loops = 0
        curves = 0
        for step in self.steps:
            for face in step.sketch.faces:
                faces += 1
                loops += len(face.loops)
                for loop in face.loops:
                    curves += len(loop.curves)
        return {
            "tokens": len(re.findall(r"<[^>]+>|[^,\s]+", self.text())),
            "sketch_extrude_pairs": len(self.steps),
            "faces": faces,
            "loops": loops,
            "curves": curves,
        }


def dequantize(value: int, lo: float = -1.0, hi: float = 1.0) -> float:
    """
    Map a 6-bit quantized value to [lo, hi].
    """
    check_q(value)
    return lo + (hi - lo) * (value / float(QMAX))

def dequantize_suo(value: int, lo: float = 0.0, hi: float = 1.4) -> float:
    """
    Map a 6-bit quantized value to [lo, hi].
    """
    check_q(value)
    return lo + (hi - lo) * (value / float(QMAX))

def dequantize_core(value: int, lo: float = -0.9, hi: float = 0.9) -> float:
    """
    Map a 6-bit quantized value to [lo, hi].
    """
    check_q(value)
    return lo + (hi - lo) * (value / float(QMAX))


# Paper terminology aliases.
dequantize_scale = dequantize_suo
dequantize_offset = dequantize_core

