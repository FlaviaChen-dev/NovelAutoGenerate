"""LLM 调用模块：全项目唯一与模型打交道的出口。

- :meth:`LLMClient.chat`：普通对话，网络错误 / 限流自动指数退避重试。
- :meth:`LLMClient.chat_json`：要求模型输出 JSON，先清洗再解析；解析失败时把错误原因与
  上次输出回喂给模型修复一次。

``openai`` 采用延迟导入：导入本模块、构造 ``LLMClient`` 都不需要安装 openai，
只有真正发起请求时才导入，便于清洗 / 解析 / 重试等纯逻辑脱离 openai 单独测试。

``extra_body`` 用于透传 OpenAI 兼容端点的私有参数（例如 Ollama 的
``{"reasoning_effort": "none"}`` 关闭 qwen3 的思考模式），不做任何解释或校验。
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

# ---- 环境变量名（见 .env.example） ----
ENV_API_KEY = "LLM_API_KEY"
ENV_BASE_URL = "LLM_BASE_URL"
ENV_MODEL = "LLM_MODEL"

# ---- 默认参数 ----
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE = 1.0
DEFAULT_BACKOFF_CAP = 30.0

#: ``use_json_mode=True`` 时随请求发送的 response_format
JSON_MODE_RESPONSE_FORMAT: dict[str, str] = {"type": "json_object"}

Message = dict[str, str]

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})
_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_+-]+)?[ \t]*\n?(.*?)```", re.DOTALL)
_MISSING = object()


# ============================================================
# 异常
# ============================================================


class LLMError(Exception):
    """LLM 相关错误的基类，便于调用方统一捕获。"""


class LLMConfigError(LLMError):
    """配置或依赖问题：缺少 API key / model、未安装 openai 等。"""


class LLMCallError(LLMError):
    """调用本身失败：网络异常、限流重试耗尽、接口返回错误等。"""


class LLMJSONError(LLMError):
    """模型输出无法解析为 JSON 对象（包括修复重试后仍失败）。"""

    def __init__(self, reason: str, *, raw_text: str) -> None:
        super().__init__(f"无法从模型输出中解析出 JSON 对象：{reason}")
        self.reason = reason
        self.raw_text = raw_text


# ============================================================
# JSON 清洗与解析（纯函数）
# ============================================================


def strip_code_fences(text: str) -> str:
    """取第一个 markdown 代码块的内容；没有代码块时返回 strip 后的原文。"""
    match = _FENCE_RE.search(text)
    if match is None:
        return text.strip()
    return match.group(1).strip()


def _scan_json_object(text: str, decoder: json.JSONDecoder) -> Any:
    """从文本中每个 ``{`` 位置起尝试解析 JSON，返回第一个 ``dict``；找不到返回 ``_MISSING``。"""
    pos = text.find("{")
    while pos != -1:
        try:
            value, _ = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            value = _MISSING
        if isinstance(value, dict):
            return value
        pos = text.find("{", pos + 1)
    return _MISSING


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取一个 JSON 对象。

    依次尝试：整段文本 -> 每个代码块内容 -> 文本中每个 ``{`` 起始位置，以容忍 JSON 被包在
    ``` 代码块里或前后夹带解释文字。任一候选解析为 ``dict`` 即返回；全部失败时抛
    :class:`LLMJSONError`（保留 ``raw_text`` 与失败原因 ``reason``）。
    """
    decoder = json.JSONDecoder()
    candidates = [text.strip(), *(block.strip() for block in _FENCE_RE.findall(text))]
    last_reason = "输出为空"
    for candidate in candidates:
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_reason = exc.msg
            value = _scan_json_object(candidate, decoder)
        if isinstance(value, dict):
            return value
        if value is _MISSING:
            continue
        last_reason = "顶层不是 JSON 对象"
    raise LLMJSONError(last_reason, raw_text=text)


# ============================================================
# 重试判定与修复提示
# ============================================================


def _is_retryable(exc: BaseException) -> bool:
    """判断异常是否值得退避重试：网络类错误与限流 / 5xx / 冲突。

    只检查 ``sys.modules`` 里已加载的 openai（真实 openai 异常必然如此），
    避免为了判定去触发 openai 导入。
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    openai = sys.modules.get("openai")
    if openai is None:
        return False
    retryable_classes = (
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.InternalServerError,
        openai.ConflictError,
    )
    if isinstance(exc, retryable_classes):
        return True
    if isinstance(exc, openai.APIStatusError):
        status_code = getattr(exc, "status_code", None)
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
        return isinstance(status_code, int) and status_code >= 500
    return False


def _repair_message(reason: str, raw_text: str) -> str:
    """组装回喂给模型的修复提示。"""
    return (
        f"你上一次的输出无法解析为 JSON 对象（原因：{reason}）。\n"
        "上一次的输出如下：\n"
        "<<<\n"
        f"{raw_text}\n"
        ">>>\n\n"
        "请只输出修正后的 JSON 对象本身，不要输出解释文字或 markdown 代码块。"
    )


def _import_openai() -> Any:
    """延迟导入 openai；未安装时给出明确的配置错误。"""
    try:
        import openai
    except ImportError as exc:
        raise LLMConfigError("未安装 openai，请先执行 `uv add openai`") from exc
    return openai


# ============================================================
# 客户端
# ============================================================


class LLMClient:
    """OpenAI 兼容接口的 LLM 客户端，全项目统一通过它调用模型。

    ``extra_body`` 非空时随每次请求原样透传（例如 Ollama 的
    ``{"reasoning_effort": "none"}``），未设置则请求里不出现该字段。
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_cap: float = DEFAULT_BACKOFF_CAP,
        use_json_mode: bool = False,
        extra_body: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key or os.environ.get(ENV_API_KEY, "")
        self.base_url = base_url or os.environ.get(ENV_BASE_URL) or None
        self.model = model or os.environ.get(ENV_MODEL, "")
        if not self.api_key:
            raise LLMConfigError(f"缺少 LLM API key：请传入 api_key 或设置环境变量 {ENV_API_KEY}")
        if not self.model:
            raise LLMConfigError(f"缺少模型名：请传入 model 或设置环境变量 {ENV_MODEL}")
        if max_retries < 0:
            raise LLMConfigError("max_retries 不能为负数")
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.use_json_mode = use_json_mode
        # 复制一份，避免调用方后续改动影响已构造的客户端
        self.extra_body: dict[str, Any] | None = dict(extra_body) if extra_body else None
        self._sleep = sleep
        self._client: Any | None = None

    def chat(self, messages: Sequence[Message]) -> str:
        """普通对话：发送消息并返回模型文本。

        网络错误、限流、5xx 会自动按指数退避重试；重试耗尽或遇到不可重试错误时抛
        :class:`LLMCallError`。
        """
        return self._request_with_retry(list(messages))

    def chat_json(self, messages: Sequence[Message]) -> dict[str, Any]:
        """要求模型返回 JSON 对象。

        返回文本先清洗再解析；解析失败时把错误原因与上次输出回喂给模型修复一次，仍失败
        抛 :class:`LLMJSONError`。调用本身失败抛 :class:`LLMCallError`。
        """
        conversation = list(messages)
        response_format = JSON_MODE_RESPONSE_FORMAT if self.use_json_mode else None
        raw_text = self._request_with_retry(conversation, response_format=response_format)
        try:
            return extract_json_object(raw_text)
        except LLMJSONError as error:
            logger.warning("模型输出不是合法 JSON，回喂修复一次：%s", error)
            reason = error.reason

        repair_messages = [
            *conversation,
            {"role": "assistant", "content": raw_text},
            {"role": "user", "content": _repair_message(reason, raw_text)},
        ]
        repaired_text = self._request_with_retry(repair_messages, response_format=response_format)
        try:
            return extract_json_object(repaired_text)
        except LLMJSONError as second_error:
            raise LLMJSONError(
                f"修复重试后仍失败：{second_error.reason}",
                raw_text=repaired_text,
            ) from second_error

    # ---- 私有实现 ----

    def _request_with_retry(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, str] | None = None,
    ) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._send(messages, response_format=response_format)
            except LLMError:
                raise
            except Exception as exc:
                if not _is_retryable(exc):
                    raise LLMCallError(f"LLM 调用失败：{exc}") from exc
                last_error = exc
                if attempt >= self.max_retries:
                    break
                delay = min(self.backoff_cap, self.backoff_base * (2**attempt))
                logger.warning(
                    "LLM 调用失败（第 %d/%d 次重试前）：%s，%.1fs 后重试",
                    attempt + 1,
                    self.max_retries,
                    exc,
                    delay,
                )
                self._sleep(delay)
        raise LLMCallError(
            f"LLM 调用在重试 {self.max_retries} 次后仍失败：{last_error}"
        ) from last_error

    def _send(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, str] | None = None,
    ) -> str:
        """真正发起一次请求；测试通过覆写本方法避免网络访问。"""
        client = self._ensure_client()
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if response_format is not None:
            kwargs["response_format"] = response_format
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        response = client.chat.completions.create(**kwargs)
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMCallError("LLM 返回结构异常：缺少 choices[0].message.content") from exc
        return content or ""

    def _ensure_client(self) -> Any:
        """延迟创建底层 openai 客户端（第一次真正调用时才导入 openai）。"""
        if self._client is None:
            openai = _import_openai()
            kwargs: dict[str, Any] = {
                "api_key": self.api_key,
                "timeout": self.timeout,
                # 重试统一由本模块控制，关掉 SDK 自带重试避免两套重试叠加
                "max_retries": 0,
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

