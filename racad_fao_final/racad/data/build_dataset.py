from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from racad.parsing import parse_sequence_text
from racad.prompts import SYSTEM_PROMPT
from racad.sequence.executor import execute_sequence, sequence_tokens, solid_to_points

#产出格式是专门给 verl 用的 预处理数据集
def build_one(item: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    uid = str(item["id"])
    prompt = str(item["prompt"])
    sequence_text = str(item["sequence"])

    sequence = parse_sequence_text(sequence_text, require_extrusion=True)
    execution = execute_sequence(sequence)
    if not execution.ok:
        raise RuntimeError(f"GT sequence does not execute: {execution.error}")

    gt_dir = out_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    sequence_path = gt_dir / f"{uid}.sequence.txt"
    points_path = gt_dir / f"{uid}.npy"
    tokens_path = gt_dir / f"{uid}.tokens.json"

    sequence_path.write_text(sequence_text.strip() + "\n", encoding="utf-8")

    points = solid_to_points(execution.solid)
    np.save(points_path, points) #把执行成功的实体表面采样成点云（默认 2000 点）

    tokens_path.write_text(
        json.dumps(sequence_tokens(sequence), ensure_ascii=False),
        encoding="utf-8",
    )#`sequence_tokens` 把序列压成 `line/arc/circle` 类型 token 列表

    return {
        "data_source": "cad",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "ability": "cad",
       # "agent_name": "racad_agent",
        "reward_model": {
            "style": "rule",
            "ground_truth": str(sequence_path),
        },
        "extra_info": {
            "uid": uid,
            "gt_sequence": str(sequence_path),
            "gt_points": str(points_path),
            "gt_tokens": str(tokens_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            try:
                records.append(build_one(item, out_dir))
            except Exception as exc:  # noqa: BLE001
                print(f"skip {item.get('id')}: {exc}")

    if not records:
        raise SystemExit("no valid samples")

    if len(records) == 1:
        train_records = records
        val_records = records
    else:
        n_val = max(1, int(len(records) * args.val_ratio))
        n_val = min(n_val, len(records) - 1)
        val_records = records[:n_val]
        train_records = records[n_val:]

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

#构建训练集 验证集
    with open(train_path, "w", encoding="utf-8") as f:
        for record in train_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for record in val_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"train: {len(train_records)} -> {train_path}")
    print(f"val:   {len(val_records)} -> {val_path}")


if __name__ == "__main__":
    main()
