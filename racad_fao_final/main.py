from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

#通常还是要打开终端，执行 `python main.py` 来启动整个流程。


ROOT = Path(__file__).resolve().parent


def train() -> None:
    model_path = os.environ.get("MODEL_PATH", "/models/racad_ccb")
    cmd = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={ROOT / 'configs'}",
        "--config-name=fao",
        f"actor_rollout_ref.model.path={model_path}",
        f"data.train_files={ROOT / 'data/train.jsonl'}",
        f"data.val_files={ROOT / 'data/val.jsonl'}",
        #Hydra 规则：命令行配置键 = 值 的优先级高于yaml文件
        *sys.argv[1:],#你可以在命令行临时覆盖超参，例如 `python main.py trainer.total_epochs=2`
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))#新开子进程，执行上面拼好的 VERL 训练命令


def build_data() -> None:
    cmd = [
        sys.executable,
        "-m",
        "racad.data.build_dataset",
        "--manifest",
        str(ROOT / "data/manifest.example.jsonl"),#原始清单 jsonl 的路径。即数据集
        "--out-dir",
        str(ROOT / "data"),#输出目录，项目根下的 `data/` 即预处理后的文件存储位置
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build-data":
        sys.argv.pop(1)
        build_data()
    else:
        train()
