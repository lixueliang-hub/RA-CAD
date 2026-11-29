from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from racad.parsing import extract_sequence_text, parse_sequence_text
from racad.sequence.executor import (
    chamfer_distance,
    execute_sequence,
    sequence_f1,
    sequence_tokens,
    solid_to_points,
    token_f1,
)


# The paper gives lambda_1, lambda_2, gamma symbolically.
# These values must be calibrated on the validation split.
LAMBDA_F1 = 0.1
LAMBDA_CD = 0.9
GAMMA_CD = 1.0


def _load_sequence_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.item()
    if not isinstance(value, str):
        return None

    path = Path(value)
    if path.exists() and path.is_file():
        return path.read_text(encoding="utf-8")

    return value


def _load_tokens(value: Any) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return [str(x) for x in value.tolist()]
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        path = Path(value)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return [str(x) for x in data]
        data = json.loads(value)
        return [str(x) for x in data]
    return None


def _load_points(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.astype(np.float64)
    if isinstance(value, str) and Path(value).exists():
        return np.load(value).astype(np.float64)
    return None


def _zero(reason: str) -> dict[str, Any]:
    return {
        "score": 0.0,
        "extra_info": {
            "valid": 0.0,
            "f1": 0.0,
            "cd": 0.0,
            "reason": reason,
        },
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict[str, Any]] = None,
):
    if not isinstance(extra_info, dict):
        extra_info = {}

    sequence_text = extract_sequence_text(solution_str)
    if sequence_text is None:
        return _zero("no CAD token sequence found")

    try:
        pred_sequence = parse_sequence_text(sequence_text, require_extrusion=True)
    except Exception as exc:  # noqa: BLE001
        return _zero(f"sequence parse error: {type(exc).__name__}: {exc}")

    gt_value = extra_info.get("gt_sequence")
    if gt_value is None:
        gt_value = ground_truth
    gt_sequence_text = _load_sequence_text(gt_value)

    if gt_sequence_text is not None:
        try:
            gt_sequence = parse_sequence_text(
                gt_sequence_text,
                require_extrusion=True,
            )
        except Exception as exc:  # noqa: BLE001
            return _zero(f"GT sequence parse error: {type(exc).__name__}: {exc}")
        f1 = sequence_f1(pred_sequence, gt_sequence)
    else:
        # Backward-compatible fallback for datasets that only have token lists.
        gt_tokens = _load_tokens(extra_info.get("gt_tokens"))
        if gt_tokens is None:
            return _zero("missing gt_sequence")
        f1 = token_f1(sequence_tokens(pred_sequence), gt_tokens)

    execution = execute_sequence(pred_sequence)
    if not execution.ok:
        # Paper formula: R_CD = 0 when the code is not executable.
        # F1 can still be non-zero in the formula; keep it for exactness.
        return {
            "score": float(LAMBDA_F1 * f1),
            "extra_info": {
                "valid": 0.0,
                "f1": float(f1),
                "cd": 0.0,
                "reason": execution.error[:2000],
            },
        }

    gt_points = _load_points(extra_info.get("gt_points"))
    if gt_points is None:
        return _zero("missing gt_points")

    try:
        pred_points = solid_to_points(execution.solid)
        cd = chamfer_distance(pred_points, gt_points)
        cd_reward = math.exp(-GAMMA_CD * cd)
        score = LAMBDA_F1 * f1 + LAMBDA_CD * cd_reward
    except Exception as exc:  # noqa: BLE001
        return _zero(f"geometry evaluation error: {type(exc).__name__}: {exc}")

    return {
        "score": float(score),
        "extra_info": {
            "valid": 1.0,
            "f1": float(f1),
            "cd": float(cd),
            "reason": "",
        },
    }
