"""可选的 SwanLab 记录器：训练循环继续保留原有 JSONL 日志。"""

import uuid
from pathlib import Path

from .config import read_json, write_json


METRIC_NAMES = {
    "train_loss": "train/loss",
    "lr": "train/learning_rate",
    "grad_norm": "train/gradient_norm",
    "target_tokens_per_update": "train/target_tokens_per_update",
    "target_tokens_per_second": "train/target_tokens_per_second",
    "val_nll": "validation/nll",
    "val_ppl": "validation/perplexity",
    "val_tokens": "validation/target_tokens",
    "fp16_overflow": "train/fp16_overflow",
}


class ExperimentTracker:
    """按配置启用监控，将参数更新步数作为图表横轴。"""

    def __init__(self, config: dict, output_dir: Path, runtime: dict, resume: bool):
        self.client = None
        settings = config.get("tracking", {})
        mode = settings.get("mode", "disabled")
        if mode == "disabled":
            return
        if mode not in ("online", "offline"):
            raise ValueError("tracking.mode 应为 disabled、online 或 offline")
        try:
            import swanlab
        except ImportError as error:
            raise ImportError('启用 SwanLab 请先执行：python -m pip install -e ".[monitor]"') from error

        # 将云端实验 ID 保存在本地，恢复训练时继续使用同一个实验。
        marker = output_dir / "swanlab-run.json"
        project = settings.get("project", "transformer-all-in-one")
        previous = read_json(marker) if resume and marker.exists() else {}
        if previous and previous["project"] != project:
            raise ValueError("恢复 SwanLab 实验时请沿用原 tracking.project")
        run_id = previous.get("id", uuid.uuid4().hex[:8])
        swanlab.init(
            project=project,
            experiment_name=settings.get("experiment_name") or output_dir.name,
            config={**config, "runtime": runtime},
            logdir=str(output_dir / "swanlog"),
            mode=mode,
            id=run_id,
            resume="allow",
        )
        self.client = swanlab
        write_json(marker, {"id": run_id, "project": project, "mode": mode})

    def log(self, record: dict):
        if self.client is None:
            return
        # 训练和验证使用同一个 step，避免把每次 log 当作一次训练更新。
        metrics = {METRIC_NAMES.get(key, key): value for key, value in record.items() if key != "step"}
        self.client.log(metrics, step=record["step"])

    def finish(self):
        if self.client is not None:
            self.client.finish()
