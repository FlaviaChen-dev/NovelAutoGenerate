""".env 文件自动加载：入口启动时从当前目录向上找最近的 ``.env`` 并写入环境变量。

只依赖标准库（不引入 python-dotenv）：

- :func:`parse_env_file`：纯函数，解析 ``KEY=VALUE`` 文本（忽略空行与 ``#`` 注释行，
  支持 ``export`` 前缀与成对引号），返回 ``dict[str, str]``。
- :func:`find_env_file`：从起始目录逐级向上找第一个存在的 ``.env``，到项目根为止。
- :func:`load_env_file`：解析指定文件并写入环境变量（默认不覆盖已有值），返回实际写入的键值。
- :func:`load_project_env`：入口启动时调用；找不到 ``.env`` 时什么都不做。

规则：``#`` 只能是整行注释（值里的 ``#`` 原样保留）；没有 ``=`` 或变量名不合法的行忽略；
成对的单/双引号会去掉，不做转义与多行值；**已存在的环境变量优先**，shell 里显式导出的值不会被覆盖。
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path

#: 默认配置文件名
ENV_FILENAME = ".env"
#: 向上查找的边界标记：遇到项目根就不再往上找
_PROJECT_MARKERS = (".git", "pyproject.toml")
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_PREFIX = "export "


def _unquote(value: str) -> str:
    """去掉成对的单引号 / 双引号；不处理转义。"""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def parse_env_file(text: str) -> dict[str, str]:
    """解析 ``.env`` 文本，返回 ``{变量名: 值}``；不符合格式的行直接忽略。"""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(_EXPORT_PREFIX):
            line = line[len(_EXPORT_PREFIX) :].lstrip()
        key, separator, value = line.partition("=")
        if not separator:
            continue
        key = key.strip()
        if not _ENV_KEY_RE.fullmatch(key):
            continue
        values[key] = _unquote(value.strip())
    return values


def find_env_file(start: str | Path | None = None) -> Path | None:
    """从 ``start``（默认当前工作目录）逐级向上找第一个存在的 ``.env``；找不到返回 ``None``。

    传文件时从它所在目录开始；每一级只看 ``<目录>/.env``，看到含 ``.git`` 或 ``pyproject.toml``
    的目录（项目根）就停止，不再往上层找。
    """
    directory = Path(start) if start is not None else Path.cwd()
    directory = directory.resolve()
    if directory.is_file():
        directory = directory.parent
    for candidate_dir in (directory, *directory.parents):
        candidate = candidate_dir / ENV_FILENAME
        if candidate.is_file():
            return candidate
        if any((candidate_dir / marker).exists() for marker in _PROJECT_MARKERS):
            break
    return None


def load_env_file(
    path: str | Path,
    *,
    environ: MutableMapping[str, str] | None = None,
    override: bool = False,
) -> dict[str, str]:
    """读取 ``path`` 指向的 ``.env`` 并写入环境变量，返回实际写入的键值。

    文件不存在时返回空字典；读取失败（权限等）打印一句提示并跳过，不中断启动。
    ``environ`` 不传时写 ``os.environ``；``override`` 为假时已存在的变量保持不变。
    """
    target = Path(path)
    if not target.is_file():
        return {}
    env = os.environ if environ is None else environ
    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError as exc:
        print(f"读取 {target} 失败，已跳过 .env 加载：{exc}")
        return {}
    applied: dict[str, str] = {}
    for key, value in parse_env_file(text).items():
        if not override and key in env:
            continue
        env[key] = value
        applied[key] = value
    return applied


def load_project_env(
    start: str | Path | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
    override: bool = False,
) -> Path | None:
    """入口启动时调用：从 ``start``（默认当前工作目录）向上找 ``.env`` 并加载。

    返回加载的 ``.env`` 路径；没找到时返回 ``None``（继续用 shell 里导出的环境变量）。
    """
    path = find_env_file(start)
    if path is None:
        return None
    load_env_file(path, environ=environ, override=override)
    return path
