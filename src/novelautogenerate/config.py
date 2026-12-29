"""模型配置模块：决定"写作阶段"用哪个模型（本地 Ollama 还是与规划同一个）。

规划阶段（大纲 / 主题 / 梗概）继续用 ``LLM_API_KEY`` / ``LLM_BASE_URL`` / ``LLM_MODEL``，
由 :class:`novelautogenerate.llm_client.LLMClient` 直接读取；本模块只负责写作阶段的
本地模型配置，全部走环境变量（见 ``.env.example``）：

- ``LLM_WRITER_ENABLED``：总开关，默认关闭；关闭时 :func:`build_writer_client_from_env`
  返回 ``None``，编排层回落到规划模型，行为与没有本地模型时完全一致。
- ``LLM_WRITER_MODEL`` / ``LLM_WRITER_BASE_URL`` / ``LLM_WRITER_API_KEY`` /
  ``LLM_WRITER_TIMEOUT`` / ``LLM_WRITER_DISABLE_THINK``：本地模型参数，未设或留空时用默认值。

环境变量留空一律等同于"未设置"（用默认值）；取值不合法抛
:class:`novelautogenerate.llm_client.LLMConfigError`，消息里点名是哪个变量。
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from novelautogenerate.llm_client import LLMClient, LLMConfigError

# ---- 写作侧环境变量名（见 .env.example） ----
ENV_WRITER_ENABLED = "LLM_WRITER_ENABLED"
ENV_WRITER_MODEL = "LLM_WRITER_MODEL"
ENV_WRITER_BASE_URL = "LLM_WRITER_BASE_URL"
ENV_WRITER_API_KEY = "LLM_WRITER_API_KEY"
ENV_WRITER_TIMEOUT = "LLM_WRITER_TIMEOUT"
ENV_WRITER_DISABLE_THINK = "LLM_WRITER_DISABLE_THINK"

# ---- 写作侧默认值（默认指向本机 Ollama 的 OpenAI 兼容端点） ----
DEFAULT_WRITER_MODEL = "qwen3:14b"
DEFAULT_WRITER_BASE_URL = "http://localhost:11434/v1"
#: Ollama 忽略该值，但 LLMClient 要求 API key 非空
DEFAULT_WRITER_API_KEY = "ollama"
#: 本地模型吞吐远低于云端（实测 qwen3:14b 约 8 tok/s），默认放宽到 10 分钟
DEFAULT_WRITER_TIMEOUT = 600.0
#: qwen3 默认带思考模式，正文写作关掉更快（Ollama 用 reasoning_effort="none" 关闭）
DEFAULT_WRITER_DISABLE_THINK = True

#: 关闭思考模式时随请求透传给 Ollama 的额外参数
DISABLE_THINK_EXTRA_BODY: dict[str, str] = {"reasoning_effort": "none"}

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class WriterSettings:
    """写作阶段的模型配置（来自环境变量）。"""

    enabled: bool = False
    model: str = DEFAULT_WRITER_MODEL
    base_url: str = DEFAULT_WRITER_BASE_URL
    api_key: str = DEFAULT_WRITER_API_KEY
    timeout: float = DEFAULT_WRITER_TIMEOUT
    disable_thinking: bool = DEFAULT_WRITER_DISABLE_THINK


def _raw(environ: Mapping[str, str], name: str) -> str:
    """取环境变量并去掉首尾空白；未设置或空白都返回空字符串。"""
    return str(environ.get(name, "") or "").strip()


def _parse_bool(environ: Mapping[str, str], name: str, default: bool) -> bool:
    """解析布尔型环境变量；留空用 ``default``，其它取值抛 ``LLMConfigError``。"""
    text = _raw(environ, name).lower()
    if not text:
        return default
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise LLMConfigError(
        f"环境变量 {name} 的取值「{_raw(environ, name)}」不合法，"
        "请填 true / false（也接受 1/0、yes/no、on/off）"
    )


def _parse_timeout(environ: Mapping[str, str], name: str, default: float) -> float:
    """解析超时秒数（正数）；留空用 ``default``，非法取值抛 ``LLMConfigError``。"""
    text = _raw(environ, name)
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        raise LLMConfigError(f"环境变量 {name} 要填秒数（比如 600），收到的是「{text}」") from None
    if value <= 0:
        raise LLMConfigError(f"环境变量 {name} 必须大于 0，收到的是「{text}」")
    return value


def load_writer_settings(environ: Mapping[str, str] | None = None) -> WriterSettings:
    """读取写作侧配置；``environ`` 不传时读 ``os.environ``。

    未设置或留空的变量使用默认值（见模块常量）；布尔与超时取值不合法抛
    ``LLMConfigError``。
    """
    source = os.environ if environ is None else environ
    return WriterSettings(
        enabled=_parse_bool(source, ENV_WRITER_ENABLED, default=False),
        model=_raw(source, ENV_WRITER_MODEL) or DEFAULT_WRITER_MODEL,
        base_url=_raw(source, ENV_WRITER_BASE_URL) or DEFAULT_WRITER_BASE_URL,
        api_key=_raw(source, ENV_WRITER_API_KEY) or DEFAULT_WRITER_API_KEY,
        timeout=_parse_timeout(source, ENV_WRITER_TIMEOUT, DEFAULT_WRITER_TIMEOUT),
        disable_thinking=_parse_bool(
            source, ENV_WRITER_DISABLE_THINK, DEFAULT_WRITER_DISABLE_THINK
        ),
    )


def build_writer_client(settings: WriterSettings) -> LLMClient | None:
    """按配置构造写作客户端；未开启本地模型时返回 ``None``。"""
    if not settings.enabled:
        return None
    extra_body = DISABLE_THINK_EXTRA_BODY if settings.disable_thinking else None
    return LLMClient(
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.model,
        timeout=settings.timeout,
        extra_body=extra_body,
    )


def build_writer_client_from_env(environ: Mapping[str, str] | None = None) -> LLMClient | None:
    """读环境变量并构造写作客户端；未开启本地模型（默认）时返回 ``None``。"""
    return build_writer_client(load_writer_settings(environ))
