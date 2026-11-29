from __future__ import annotations

import math
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import cadquery as cq
import numpy as np
import trimesh

from racad.schema import (
    Arc,
    CADSequence,
    Circle,
    Extrusion,
    Face,
    Line,
    Loop,
    Sketch,
    Step,
    curve_start,
    dequantize,
    dequantize_offset,
    dequantize_scale,
)

#执行预测的CAD序列，并且给出F1 CD算法

TOL = 1e-6
CIRCLE_TOL = 5e-2
STRICT_HOLE_CHECK = False
ROTATION_MODE = "dequantize"  # "raw" or "dequantize"


class CadExecutionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        step: Optional[int] = None,
        face: Optional[int] = None,
        loop: Optional[int] = None,
        curve: Optional[int] = None,
    ) -> None:
        self.message = message
        self.step = step
        self.face = face
        self.loop = loop
        self.curve = curve
        super().__init__(self.location_text())

    def location_text(self) -> str:
        parts: list[str] = []
        if self.step is not None:
            parts.append(f"Sketch-Extrude {self.step + 1}")
        if self.face is not None:
            parts.append(f"Face {self.face + 1}")
        if self.loop is not None:
            parts.append(f"Loop {self.loop + 1}")
        if self.curve is not None:
            parts.append(f"Curve {self.curve + 1}")
        prefix = " ".join(parts)
        return f"{prefix}: {self.message}" if prefix else self.message


@dataclass
class ExecutionIssue:
    step: Optional[int]
    face: Optional[int]
    loop: Optional[int]
    curve: Optional[int]
    message: str


@dataclass
class ExecutionResult:
    ok: bool
    error: str = ""
    solid: Optional[cq.Shape] = None
    issues: list[ExecutionIssue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _dq(value: int) -> float:
    return dequantize(value, -1.0, 1.0)


def _dq_point(point: tuple[int, int]) -> tuple[float, float]:
    return _dq(point[0]), _dq(point[1])


def _circle_center_radius(circle: Circle) -> tuple[float, float, float]:
    points = np.asarray(
        [
            [_dq(circle.x0), _dq(circle.y0)],
            [_dq(circle.x1), _dq(circle.y1)],
            [_dq(circle.x2), _dq(circle.y2)],
            [_dq(circle.x3), _dq(circle.y3)],
        ],
        dtype=float,
    )

    # Least-squares circle fit:
    # 2*x*cx + 2*y*cy + c = x^2 + y^2
    a = np.column_stack([2.0 * points[:, 0], 2.0 * points[:, 1], np.ones(4)])
    b = points[:, 0] ** 2 + points[:, 1] ** 2
    solution, _, _, _ = np.linalg.lstsq(a, b, rcond=None)

    cx = float(solution[0])
    cy = float(solution[1])
    radius = float(math.sqrt(max(cx * cx + cy * cy + solution[2], 0.0)))
    if radius <= TOL:
        raise CadExecutionError("circle radius is zero")

    residuals = np.abs(np.linalg.norm(points - np.array([cx, cy]), axis=1) - radius)
    if float(residuals.max()) > CIRCLE_TOL:
        raise CadExecutionError(
            f"circle points are not concyclic (max residual {residuals.max():.4f})"
        )

    return cx, cy, radius


def _loop_to_workplane(
    loop: Loop,
    *,
    step_index: int,
    face_index: int,
    loop_index: int,
) -> cq.Workplane:
    if len(loop.curves) == 1 and isinstance(loop.curves[0], Circle):
        try:
            cx, cy, radius = _circle_center_radius(loop.curves[0])
            return cq.Workplane("XY").center(cx, cy).circle(radius)
        except CadExecutionError as exc:
            raise CadExecutionError(
                exc.message,
                step=step_index,
                face=face_index,
                loop=loop_index,
                curve=0,
            ) from exc

    starts = [curve_start(curve) for curve in loop.curves]
    endpoints = loop.endpoints()

    wp = cq.Workplane("XY").moveTo(*_dq_point(starts[0]))

    for curve_index, (curve, end_q) in enumerate(zip(loop.curves, endpoints)):
        end = _dq_point(end_q)
        try:
            if isinstance(curve, Line):
                wp = wp.lineTo(*end)
            elif isinstance(curve, Arc):
                control = (_dq(curve.x1), _dq(curve.y1))
                wp = wp.threePointArc(control, end)
            else:
                raise CadExecutionError(
                    "circle must be the only curve in its loop"
                )
        except CadExecutionError as exc:
            raise CadExecutionError(
                exc.message,
                step=step_index,
                face=face_index,
                loop=loop_index,
                curve=curve_index,
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise CadExecutionError(
                f"{type(exc).__name__}: {exc}",
                step=step_index,
                face=face_index,
                loop=loop_index,
                curve=curve_index,
            ) from exc

    return wp.close()


def _extrude_loop(
    loop: Loop,
    upper: float,
    lower: float,
    *,
    step_index: int,
    face_index: int,
    loop_index: int,
) -> cq.Shape:
    wp = _loop_to_workplane(
        loop,
        step_index=step_index,
        face_index=face_index,
        loop_index=loop_index,
    )

    parts: list[cq.Shape] = []
    if abs(upper) > TOL:
        parts.append(wp.extrude(upper).val())
    if abs(lower) > TOL:
        parts.append(wp.extrude(-lower).val())

    if not parts:
        raise CadExecutionError(
            "extrusion has zero upper and lower height",
            step=step_index,
            face=face_index,
            loop=loop_index,
        )

    solid = parts[0]
    for part in parts[1:]:
        solid = solid.fuse(part)
    return solid.clean()


def _face_solid(
    face: Face,
    upper: float,
    lower: float,
    *,
    step_index: int,
    face_index: int,
) -> cq.Shape:
    outer = _extrude_loop(
        face.loops[0],
        upper,
        lower,
        step_index=step_index,
        face_index=face_index,
        loop_index=0,
    )

    for loop_index, hole_loop in enumerate(face.loops[1:], start=1):
        hole = _extrude_loop(
            hole_loop,
            upper,
            lower,
            step_index=step_index,
            face_index=face_index,
            loop_index=loop_index,
        )
        before = outer.Volume()
        outer = outer.cut(hole)
        if STRICT_HOLE_CHECK:
            after = outer.Volume()
            if abs(before - after) <= 1e-9:
                raise CadExecutionError(
                    "hole is outside the outer loop",
                    step=step_index,
                    face=face_index,
                    loop=loop_index,
                )

    return outer.clean()


def _sketch_solid(
    sketch: Sketch,
    upper: float,
    lower: float,
    *,
    step_index: int,
) -> cq.Shape:
    solids = [
        _face_solid(
            face,
            upper,
            lower,
            step_index=step_index,
            face_index=face_index,
        )
        for face_index, face in enumerate(sketch.faces)
    ]
    solid = solids[0]
    for part in solids[1:]:
        solid = solid.fuse(part)
    return solid.clean()


def _rotation_from_quantized(values: tuple[int, ...]) -> np.ndarray:
    if ROTATION_MODE == "raw":
        matrix = np.asarray(values, dtype=float).reshape(3, 3)
    elif ROTATION_MODE == "dequantize":
        matrix = np.asarray([_dq(v) for v in values], dtype=float).reshape(3, 3)
    else:
        raise CadExecutionError(f"unknown ROTATION_MODE: {ROTATION_MODE}")

    if np.allclose(matrix, 0.0):
        return np.eye(3)

    # Project a possibly quantized matrix back to SO(3).
    u, _, vt = np.linalg.svd(matrix)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def _transform_solid(solid: cq.Shape, extrusion: Extrusion) -> cq.Shape:
    scale = dequantize_scale(extrusion.scale_quan)
    if scale <= TOL:
        raise CadExecutionError("scale must be positive")

    rotation = _rotation_from_quantized(extrusion.ext_r)

    translation = np.asarray(
        [_dq(v) for v in extrusion.ext_t],
        dtype=float,
    )
    offset = np.asarray(
        [
            dequantize_offset(extrusion.offset_quan[0]),
            dequantize_offset(extrusion.offset_quan[1]),
            0.0,
        ],
        dtype=float,
    )
    translation = translation + offset

    matrix = [
        [
            float(rotation[0, 0] * scale),
            float(rotation[0, 1] * scale),
            float(rotation[0, 2] * scale),
        ],
        [
            float(rotation[1, 0] * scale),
            float(rotation[1, 1] * scale),
            float(rotation[1, 2] * scale),
        ],
        [
            float(rotation[2, 0] * scale),
            float(rotation[2, 1] * scale),
            float(rotation[2, 2] * scale),
        ],
    ]

    solid = solid.transformShape(matrix).clean()
    return solid.translate(
        cq.Vector(
            float(translation[0]),
            float(translation[1]),
            float(translation[2]),
        )
    )


def _step_solid(step: Step, step_index: int) -> cq.Shape:
    if step.extrusion is None:
        raise CadExecutionError(
            "step has no extrusion",
            step=step_index,
        )

    upper = _dq(step.extrusion.ext_v[0])
    lower = _dq(step.extrusion.ext_v[1])

    solid = _sketch_solid(
        step.sketch,
        upper,
        lower,
        step_index=step_index,
    )
    try:
        return _transform_solid(solid, step.extrusion)
    except CadExecutionError as exc:
        raise CadExecutionError(
            exc.message,
            step=step_index,
            face=exc.face,
            loop=exc.loop,
            curve=exc.curve,
        ) from exc


def build_sequence(sequence: CADSequence) -> cq.Shape:
    sequence.validate(require_extrusion=True)

    solid: Optional[cq.Shape] = None

    for step_index, step in enumerate(sequence.steps):
        part = _step_solid(step, step_index)
        op = step.extrusion.operation

        if op == "add":
            solid = part if solid is None else solid.fuse(part)
        elif op == "cut":
            if solid is None:
                raise CadExecutionError(
                    "cut before any add operation",
                    step=step_index,
                )
            solid = solid.cut(part)
        elif op == "intersect":
            if solid is None:
                raise CadExecutionError(
                    "intersect before any add operation",
                    step=step_index,
                )
            solid = solid.intersect(part)
        else:
            raise CadExecutionError(
                f"unknown operation: {op}",
                step=step_index,
            )

        if solid is not None:
            solid = solid.clean()
            if not solid.isValid():
                raise CadExecutionError(
                    "boolean result is not a valid solid",
                    step=step_index,
                )

    if solid is None:
        raise CadExecutionError("sequence produced no geometry")
    return solid


def execute_sequence(sequence: CADSequence) -> ExecutionResult:
    stats = sequence.stats()
    try:
        solid = build_sequence(sequence)
        return ExecutionResult(ok=True, solid=solid, stats=stats)
    except CadExecutionError as exc:
        issue = ExecutionIssue(
            step=exc.step,
            face=exc.face,
            loop=exc.loop,
            curve=exc.curve,
            message=exc.message,
        )
        return ExecutionResult(
            ok=False,
            error=str(exc),
            issues=[issue],
            stats=stats,
        )
    except Exception as exc:  # noqa: BLE001
        issue = ExecutionIssue(
            step=None,
            face=None,
            loop=None,
            curve=None,
            message=f"{type(exc).__name__}: {exc}",
        )
        return ExecutionResult(
            ok=False,
            error=str(exc),
            issues=[issue],
            stats=stats,
        )


def _mesh_points(stl_path: str, n_points: int) -> np.ndarray:
    mesh = trimesh.load(stl_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if len(mesh.faces) == 0:
        raise CadExecutionError("generated STL has no faces")
    points, _ = trimesh.sample.sample_surface(mesh, n_points)
    return np.asarray(points, dtype=np.float64)


def solid_to_points(
    solid: cq.Shape,
    n_points: int = 2000,
    stl_path: Optional[str] = None,
) -> np.ndarray:
    if stl_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".stl", delete=False)
        tmp.close()
        stl_path = tmp.name

    cq.exporters.export(solid, stl_path)
    return _mesh_points(stl_path, n_points)


def sequence_to_points(
    sequence: CADSequence,
    n_points: int = 2000,
    stl_path: Optional[str] = None,
) -> tuple[np.ndarray, cq.Shape]:
    solid = build_sequence(sequence)
    points = solid_to_points(solid, n_points=n_points, stl_path=stl_path)
    return points, solid


def step_type_counts(step: Step) -> dict[str, int]:
    return step.type_counts()


def sequence_f1(pred: CADSequence, gt: CADSequence) -> float:
    """Paper-style F1 per primitive type within each sketch-extrude segment."""
    pred_counts = [step_type_counts(step) for step in pred.steps]
    gt_counts = [step_type_counts(step) for step in gt.steps]

    per_type: list[float] = []
    zero = {"line": 0, "arc": 0, "circle": 0}
    num_steps = max(len(pred_counts), len(gt_counts))
    for kind in ("line", "arc", "circle"):
        f1s: list[float] = []
        for index in range(num_steps):
            pred_count = pred_counts[index] if index < len(pred_counts) else zero
            gt_count = gt_counts[index] if index < len(gt_counts) else zero
            p = pred_count[kind]
            g = gt_count[kind]
            if p == 0 and g == 0:
                continue
            m = min(p, g)
            precision = m / p if p else 0.0
            recall = m / g if g else 0.0
            if precision + recall == 0:
                f1s.append(0.0)
            else:
                f1s.append(2.0 * precision * recall / (precision + recall))
        per_type.append(sum(f1s) / len(f1s) if f1s else 0.0)

    return sum(per_type) / 3.0


def sequence_tokens(sequence: CADSequence) -> list[str]:

    tokens: list[str] = []
    for step in sequence.steps:
        counts = step.type_counts()
        for kind in ("line", "arc", "circle"):
            tokens.extend([kind] * counts[kind])
    return tokens


def token_f1(pred: list[str], gt: list[str]) -> float:
    if not pred and not gt:
        return 1.0
    if not pred or not gt:
        return 0.0

    p = Counter(pred)
    g = Counter(gt)
    common = sum((p & g).values())

    precision = common / len(pred)
    recall = common / len(gt)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def chamfer_distance(pred_points: np.ndarray, gt_points: np.ndarray) -> float:
    if pred_points is None or gt_points is None:
        return float("inf")

    # Paper: normalize by the maximum absolute coordinate, no centering.
    scale = float(max(np.abs(gt_points).max(), 1e-9))
    a = pred_points / scale
    b = gt_points / scale

    from scipy.spatial import cKDTree

    d_ab_sq, _ = cKDTree(b).query(a, k=1)
    d_ba_sq, _ = cKDTree(a).query(b, k=1)
    return float((d_ab_sq ** 2).mean() + (d_ba_sq ** 2).mean())

