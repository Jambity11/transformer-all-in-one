"""项目路径、TOML 配置，以及小型 JSON 元数据的读写。"""

import hashlib
import json
import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path: str | Path) -> Path:
    """配置里的相对路径统一相对于项目根目录。"""
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict):
    """先写临时文件，再替换完成标记；中断后可以重新执行当前阶段。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def fingerprint(value: dict) -> str:
    """为数据设置和词表生成稳定标识，供缓存复用与恢复训练核对。"""
    content = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def load_config(path: str | Path) -> dict:
    with project_path(path).open("rb") as file:
        config = tomllib.load(file)
    for section in ("model", "data", "training"):
        if section not in config:
            raise ValueError(f"配置缺少 [{section}]：{path}")
    return config
