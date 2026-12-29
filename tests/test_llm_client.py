"""llm_client 测试：JSON 清洗解析、重试退避、修复重试与延迟导入（无真实网络）。"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx2
import openai

from novelautogenerate.llm_client import (
    LLMCallError,
    LLMClient,
    LLMConfigError,
    LLMJSONError,
    extract_json_object,
    strip_code_fences,
)

MESSAGES = [{"role": "user", "content": "写个开头"}]

# 重试与修复告警是预期行为，测试中不打印到 stderr
_llm_logger = logging.getLogger("novelautogenerate.llm_client")
_llm_logger.addHandler(logging.NullHandler())
_llm_logger.propagate = False


class ScriptedClient(LLMClient):
    """脚本化响应替代真实网络：_send 按序返回文本或抛出异常，并记录收到的请求。"""

    def __init__(self, responses, **kwargs) -> None:
        kwargs.setdefault("api_key", "test-key")
        kwargs.setdefault("model", "test-model")
        kwargs.setdefault("max_retries", 2)
        self.sleeps: list[float] = []
        kwargs.setdefault("sleep", self.sleeps.append)
        super().__init__(**kwargs)
        self.responses = list(responses)
        self.received: list[tuple[list[dict[str, str]], dict[str, str] | None]] = []

    def _send(self, messages, *, response_format=None):
        self.received.append((messages, response_format))
        if not self.responses:
            raise AssertionError("脚本化响应已用尽")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def make_status_error(error_cls, status_code: int) -> Exception:
    request = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx2.Response(status_code, request=request)
    return error_cls("boom", response=response, body=None)


class JsonCleaningTestCase(unittest.TestCase):
    def test_plain_json(self) -> None:
        self.assertEqual(extract_json_object('{"title": "雾港"}'), {"title": "雾港"})

    def test_json_in_code_fence_with_prose(self) -> None:
        text = '好的，下面是大纲：\n```json\n{"title": "雾港"}\n```\n希望有帮助。'
        self.assertEqual(extract_json_object(text), {"title": "雾港"})
        self.assertEqual(strip_code_fences(text), '{"title": "雾港"}')

    def test_json_with_prefix_and_suffix_prose(self) -> None:
        text = '好的，这是结果：{"a": {"b": 1}} 以上，如有问题请告知。'
        self.assertEqual(extract_json_object(text), {"a": {"b": 1}})

    def test_brace_in_prose_before_json(self) -> None:
        text = '注意 { 不是 JSON }，真正的输出是：{"ok": true}'
        self.assertEqual(extract_json_object(text), {"ok": True})

    def test_strip_code_fences_without_block(self) -> None:
        self.assertEqual(strip_code_fences("  纯文本  \n"), "纯文本")

    def test_invalid_text_raises_json_error(self) -> None:
        with self.assertRaises(LLMJSONError) as ctx:
            extract_json_object("抱歉，我这次只能给你一段人话。")
        self.assertEqual(ctx.exception.raw_text, "抱歉，我这次只能给你一段人话。")
        self.assertTrue(ctx.exception.reason)

    def test_empty_text_raises_json_error(self) -> None:
        with self.assertRaises(LLMJSONError):
            extract_json_object("   ")

    def test_top_level_array_rejected(self) -> None:
        with self.assertRaises(LLMJSONError) as ctx:
            extract_json_object("[1, 2, 3]")
        self.assertIn("顶层", ctx.exception.reason)

    def test_top_level_scalar_rejected(self) -> None:
        for text in ("123", "true", '"文本"', "null"):
            with self.subTest(text=text):
                with self.assertRaises(LLMJSONError) as ctx:
                    extract_json_object(text)
                self.assertIn("顶层", ctx.exception.reason)

    def test_nested_object_and_braces_inside_strings(self) -> None:
        payload = {"note": "里层有 } 和 { 但不是结构", "nested": {"a": {"b": [1, 2]}}}
        text = json.dumps(payload, ensure_ascii=False)
        self.assertEqual(extract_json_object(text), payload)

        wrapped = f"前缀说明 {text} 后缀说明"
        self.assertEqual(extract_json_object(wrapped), payload)

    def test_fenced_json_without_language_tag(self) -> None:
        self.assertEqual(extract_json_object('```\n{"ok": true}\n```'), {"ok": True})

    def test_multiple_code_fences_first_block_is_not_json(self) -> None:
        text = (
            "先说一句：\n```text\n这不是 JSON\n```\n"
            '真正的结果：\n```json\n{"ok": true}\n```'
        )
        self.assertEqual(strip_code_fences(text), "这不是 JSON")
        self.assertEqual(extract_json_object(text), {"ok": True})

    def test_unmatched_braces_raise_json_error(self) -> None:
        for text in ('{"a": 1', "只有 { 和 } 的说明"):
            with self.subTest(text=text):
                with self.assertRaises(LLMJSONError) as ctx:
                    extract_json_object(text)
                self.assertEqual(ctx.exception.raw_text, text)
                self.assertTrue(ctx.exception.reason)


class ChatTestCase(unittest.TestCase):
    def test_chat_returns_text(self) -> None:
        client = ScriptedClient(["你好"])
        self.assertEqual(client.chat(MESSAGES), "你好")
        self.assertEqual(len(client.received), 1)
        self.assertEqual(client.sleeps, [])

    def test_chat_retries_with_exponential_backoff(self) -> None:
        client = ScriptedClient([TimeoutError("t"), ConnectionError("c"), "ok"])
        self.assertEqual(client.chat(MESSAGES), "ok")
        self.assertEqual(len(client.received), 3)
        self.assertEqual(client.sleeps, [1.0, 2.0])

    def test_chat_backoff_is_capped(self) -> None:
        client = ScriptedClient(
            [TimeoutError("t"), TimeoutError("t"), TimeoutError("t")],
            backoff_base=10.0,
            backoff_cap=15.0,
        )
        with self.assertRaises(LLMCallError):
            client.chat(MESSAGES)
        self.assertEqual(client.sleeps, [10.0, 15.0])

    def test_chat_raises_after_retries_exhausted(self) -> None:
        client = ScriptedClient([TimeoutError("t"), TimeoutError("t"), TimeoutError("t")])
        with self.assertRaises(LLMCallError) as ctx:
            client.chat(MESSAGES)
        self.assertIsInstance(ctx.exception.__cause__, TimeoutError)
        self.assertEqual(len(client.received), 3)
        self.assertEqual(client.sleeps, [1.0, 2.0])

    def test_chat_does_not_retry_non_retryable(self) -> None:
        client = ScriptedClient([ValueError("bad request")])
        with self.assertRaises(LLMCallError):
            client.chat(MESSAGES)
        self.assertEqual(len(client.received), 1)
        self.assertEqual(client.sleeps, [])

    def test_chat_retries_on_openai_rate_limit(self) -> None:
        client = ScriptedClient([make_status_error(openai.RateLimitError, 429), "ok"])
        self.assertEqual(client.chat(MESSAGES), "ok")
        self.assertEqual(len(client.received), 2)
        self.assertEqual(client.sleeps, [1.0])

    def test_chat_does_not_retry_openai_auth_error(self) -> None:
        client = ScriptedClient([make_status_error(openai.AuthenticationError, 401)])
        with self.assertRaises(LLMCallError):
            client.chat(MESSAGES)
        self.assertEqual(len(client.received), 1)
        self.assertEqual(client.sleeps, [])

    def test_chat_retries_on_openai_internal_server_error(self) -> None:
        client = ScriptedClient([make_status_error(openai.InternalServerError, 500), "ok"])
        self.assertEqual(client.chat(MESSAGES), "ok")
        self.assertEqual(len(client.received), 2)
        self.assertEqual(client.sleeps, [1.0])

    def test_chat_retries_on_openai_conflict_error(self) -> None:
        client = ScriptedClient([make_status_error(openai.ConflictError, 409), "ok"])
        self.assertEqual(client.chat(MESSAGES), "ok")
        self.assertEqual(len(client.received), 2)
        self.assertEqual(client.sleeps, [1.0])

    def test_chat_does_not_retry_bad_request(self) -> None:
        client = ScriptedClient([make_status_error(openai.APIStatusError, 400)])
        with self.assertRaises(LLMCallError):
            client.chat(MESSAGES)
        self.assertEqual(len(client.received), 1)
        self.assertEqual(client.sleeps, [])


class ChatJsonTestCase(unittest.TestCase):
    def test_chat_json_returns_dict(self) -> None:
        client = ScriptedClient(['```json\n{"title": "雾港"}\n```'])
        self.assertEqual(client.chat_json(MESSAGES), {"title": "雾港"})
        self.assertEqual(len(client.received), 1)

    def test_chat_json_repairs_once_with_raw_output_and_reason(self) -> None:
        bad = "抱歉，我忘了输出 JSON。"
        client = ScriptedClient([bad, '{"title": "雾港"}'])

        self.assertEqual(client.chat_json(MESSAGES), {"title": "雾港"})
        self.assertEqual(len(client.received), 2)

        repair_messages, _ = client.received[1]
        self.assertEqual(repair_messages[0], MESSAGES[0])
        self.assertEqual(repair_messages[1], {"role": "assistant", "content": bad})
        self.assertEqual(repair_messages[2]["role"], "user")
        repair_text = repair_messages[2]["content"]
        self.assertIn(bad, repair_text)
        self.assertIn("无法解析为 JSON", repair_text)
        self.assertIn("只输出修正后的 JSON 对象", repair_text)

    def test_chat_json_raises_after_failed_repair(self) -> None:
        client = ScriptedClient(["乱码一", "乱码二"])
        with self.assertRaises(LLMJSONError) as ctx:
            client.chat_json(MESSAGES)
        self.assertEqual(ctx.exception.raw_text, "乱码二")
        self.assertIn("修复重试后仍失败", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, LLMJSONError)
        # 只修复一次：首次请求 + 修复请求
        self.assertEqual(len(client.received), 2)

    def test_chat_json_empty_output_triggers_repair(self) -> None:
        client = ScriptedClient(["  \n\t ", '{"title": "雾港"}'])

        self.assertEqual(client.chat_json(MESSAGES), {"title": "雾港"})
        self.assertEqual(len(client.received), 2)
        repair_text = client.received[1][0][2]["content"]
        self.assertIn("输出为空", repair_text)

    def test_chat_json_repair_output_is_cleaned(self) -> None:
        client = ScriptedClient(["乱码", '```json\n{"title": "雾港"}\n```'])

        self.assertEqual(client.chat_json(MESSAGES), {"title": "雾港"})
        self.assertEqual(len(client.received), 2)

    def test_chat_json_top_level_array_triggers_repair(self) -> None:
        client = ScriptedClient(["[1, 2, 3]", '{"ok": true}'])

        self.assertEqual(client.chat_json(MESSAGES), {"ok": True})
        self.assertEqual(len(client.received), 2)
        repair_text = client.received[1][0][2]["content"]
        self.assertIn("顶层不是 JSON 对象", repair_text)

    def test_chat_json_repair_call_error_propagates(self) -> None:
        client = ScriptedClient(["乱码", TimeoutError("修复时超时")], max_retries=0)

        with self.assertRaises(LLMCallError) as ctx:
            client.chat_json(MESSAGES)
        self.assertIsInstance(ctx.exception.__cause__, TimeoutError)
        self.assertEqual(len(client.received), 2)

    def test_chat_json_uses_json_mode_when_enabled(self) -> None:
        client = ScriptedClient(['{"a": 1}', "乱码", '{"a": 2}'], use_json_mode=True)
        self.assertEqual(client.chat_json(MESSAGES), {"a": 1})
        self.assertEqual(client.chat_json(MESSAGES), {"a": 2})
        self.assertEqual(len(client.received), 3)
        for _, response_format in client.received:
            self.assertEqual(response_format, {"type": "json_object"})

    def test_chat_json_without_json_mode_sends_no_response_format(self) -> None:
        client = ScriptedClient(['{"a": 1}'])
        client.chat_json(MESSAGES)
        self.assertIsNone(client.received[0][1])

    def test_chat_json_propagates_call_error(self) -> None:
        client = ScriptedClient([TimeoutError("t"), TimeoutError("t"), TimeoutError("t")])
        with self.assertRaises(LLMCallError):
            client.chat_json(MESSAGES)
        self.assertEqual(len(client.received), 3)


class ConfigAndLazyImportTestCase(unittest.TestCase):
    def test_missing_api_key_raises_config_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigError):
                LLMClient(model="test-model")

    def test_missing_model_raises_config_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigError):
                LLMClient(api_key="test-key")

    def test_negative_max_retries_raises_config_error(self) -> None:
        with self.assertRaises(LLMConfigError):
            LLMClient(api_key="test-key", model="test-model", max_retries=-1)

    def test_reads_settings_from_env(self) -> None:
        env = {"LLM_API_KEY": "env-key", "LLM_MODEL": "env-model", "LLM_BASE_URL": "http://x"}
        with mock.patch.dict(os.environ, env, clear=True):
            client = LLMClient()
        self.assertEqual(client.api_key, "env-key")
        self.assertEqual(client.model, "env-model")
        self.assertEqual(client.base_url, "http://x")

    def test_importing_module_does_not_import_openai(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        code = "import sys; import novelautogenerate.llm_client; print('openai' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "False")

    def test_missing_openai_raises_config_error_without_retry(self) -> None:
        client = LLMClient(api_key="test-key", model="test-model", sleep=lambda _: None)
        with mock.patch.dict(sys.modules, {"openai": None}):
            with self.assertRaises(LLMConfigError):
                client.chat(MESSAGES)
            self.assertIsNone(client._client)


class RecordingSDKClient:
    """假的 openai SDK 客户端：记录 create() 收到的参数，返回固定文本。"""

    def __init__(self, content: str = "ok") -> None:
        self.calls: list[dict] = []
        self.content = content
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class SDKClient(LLMClient):
    """用假 SDK 客户端跑真实的 _send：断言请求参数，不发网络。"""

    def __init__(self, content: str = "ok", **kwargs) -> None:
        kwargs.setdefault("api_key", "test-key")
        kwargs.setdefault("model", "test-model")
        super().__init__(**kwargs)
        self.sdk = RecordingSDKClient(content=content)

    def _ensure_client(self):
        return self.sdk


class ExtraBodyTestCase(unittest.TestCase):
    def test_extra_body_forwarded_to_sdk(self) -> None:
        client = SDKClient(extra_body={"reasoning_effort": "none"})

        self.assertEqual(client.chat(MESSAGES), "ok")
        self.assertEqual(client.sdk.calls[0]["extra_body"], {"reasoning_effort": "none"})

    def test_extra_body_absent_by_default(self) -> None:
        client = SDKClient()

        client.chat(MESSAGES)
        self.assertNotIn("extra_body", client.sdk.calls[0])

    def test_empty_extra_body_treated_as_absent(self) -> None:
        client = SDKClient(extra_body={})

        client.chat(MESSAGES)
        self.assertNotIn("extra_body", client.sdk.calls[0])

    def test_extra_body_is_copied_at_construction(self) -> None:
        payload = {"reasoning_effort": "none"}
        client = SDKClient(extra_body=payload)

        payload["reasoning_effort"] = "high"

        self.assertEqual(client.extra_body, {"reasoning_effort": "none"})

    def test_extra_body_sent_with_json_mode_and_temperature(self) -> None:
        client = SDKClient(
            content='{"a": 1}',
            extra_body={"reasoning_effort": "none"},
            use_json_mode=True,
            temperature=0.4,
        )

        self.assertEqual(client.chat_json(MESSAGES), {"a": 1})
        kwargs = client.sdk.calls[0]
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["extra_body"], {"reasoning_effort": "none"})
        self.assertEqual(kwargs["temperature"], 0.4)


if __name__ == "__main__":
    unittest.main()
