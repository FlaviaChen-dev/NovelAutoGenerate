"""config 测试：写作侧环境变量解析与客户端构造（不联网、不动真实环境）。"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from novelautogenerate.config import (
    DEFAULT_WRITER_API_KEY,
    DEFAULT_WRITER_BASE_URL,
    DEFAULT_WRITER_MODEL,
    DEFAULT_WRITER_TIMEOUT,
    DISABLE_THINK_EXTRA_BODY,
    ENV_WRITER_API_KEY,
    ENV_WRITER_BASE_URL,
    ENV_WRITER_DISABLE_THINK,
    ENV_WRITER_ENABLED,
    ENV_WRITER_MODEL,
    ENV_WRITER_TIMEOUT,
    WriterSettings,
    build_writer_client,
    build_writer_client_from_env,
    load_writer_settings,
)
from novelautogenerate.llm_client import LLMConfigError


class LoadWriterSettingsTestCase(unittest.TestCase):
    def test_defaults_when_env_empty(self) -> None:
        settings = load_writer_settings({})

        self.assertEqual(
            settings,
            WriterSettings(
                enabled=False,
                model=DEFAULT_WRITER_MODEL,
                base_url=DEFAULT_WRITER_BASE_URL,
                api_key=DEFAULT_WRITER_API_KEY,
                timeout=DEFAULT_WRITER_TIMEOUT,
                disable_thinking=True,
            ),
        )

    def test_all_env_vars_override_defaults(self) -> None:
        env = {
            ENV_WRITER_ENABLED: "true",
            ENV_WRITER_MODEL: "qwen3:8b",
            ENV_WRITER_BASE_URL: "http://127.0.0.1:1234/v1",
            ENV_WRITER_API_KEY: "local-key",
            ENV_WRITER_TIMEOUT: "900",
            ENV_WRITER_DISABLE_THINK: "false",
        }

        settings = load_writer_settings(env)

        self.assertEqual(
            settings,
            WriterSettings(
                enabled=True,
                model="qwen3:8b",
                base_url="http://127.0.0.1:1234/v1",
                api_key="local-key",
                timeout=900.0,
                disable_thinking=False,
            ),
        )

    def test_blank_values_fall_back_to_defaults(self) -> None:
        env = {
            ENV_WRITER_MODEL: "   ",
            ENV_WRITER_BASE_URL: "",
            ENV_WRITER_API_KEY: " ",
            ENV_WRITER_TIMEOUT: "  ",
            ENV_WRITER_DISABLE_THINK: "",
        }

        settings = load_writer_settings(env)

        self.assertEqual(settings.model, DEFAULT_WRITER_MODEL)
        self.assertEqual(settings.base_url, DEFAULT_WRITER_BASE_URL)
        self.assertEqual(settings.api_key, DEFAULT_WRITER_API_KEY)
        self.assertEqual(settings.timeout, DEFAULT_WRITER_TIMEOUT)
        self.assertTrue(settings.disable_thinking)

    def test_values_are_stripped(self) -> None:
        settings = load_writer_settings(
            {ENV_WRITER_MODEL: "  qwen3:14b  ", ENV_WRITER_TIMEOUT: " 300 "}
        )

        self.assertEqual(settings.model, "qwen3:14b")
        self.assertEqual(settings.timeout, 300.0)

    def test_truthy_and_falsy_spellings(self) -> None:
        for text in ("1", "true", "TRUE", "yes", "On", "  true  "):
            with self.subTest(text=text):
                self.assertTrue(load_writer_settings({ENV_WRITER_ENABLED: text}).enabled)
        for text in ("0", "false", "FALSE", "no", "Off", " off "):
            with self.subTest(text=text):
                self.assertFalse(load_writer_settings({ENV_WRITER_ENABLED: text}).enabled)

    def test_invalid_boolean_names_the_variable(self) -> None:
        with self.assertRaises(LLMConfigError) as ctx:
            load_writer_settings({ENV_WRITER_ENABLED: "maybe"})

        message = str(ctx.exception)
        self.assertIn(ENV_WRITER_ENABLED, message)
        self.assertIn("maybe", message)

    def test_invalid_disable_think_boolean_rejected(self) -> None:
        with self.assertRaises(LLMConfigError) as ctx:
            load_writer_settings({ENV_WRITER_DISABLE_THINK: "关闭"})

        self.assertIn(ENV_WRITER_DISABLE_THINK, str(ctx.exception))

    def test_invalid_timeout_names_the_variable(self) -> None:
        for text in ("abc", "0", "-5"):
            with self.subTest(text=text), self.assertRaises(LLMConfigError) as ctx:
                load_writer_settings({ENV_WRITER_TIMEOUT: text})
            self.assertIn(ENV_WRITER_TIMEOUT, str(ctx.exception))

    def test_reads_os_environ_by_default(self) -> None:
        with mock.patch.dict(os.environ, {ENV_WRITER_ENABLED: "true"}, clear=True):
            settings = load_writer_settings()

        self.assertTrue(settings.enabled)


class BuildWriterClientTestCase(unittest.TestCase):
    def test_disabled_returns_none(self) -> None:
        self.assertIsNone(build_writer_client(WriterSettings()))
        self.assertIsNone(build_writer_client_from_env({}))
        self.assertIsNone(
            build_writer_client_from_env(
                {ENV_WRITER_ENABLED: "false", ENV_WRITER_MODEL: "qwen3:14b"}
            )
        )

    def test_enabled_client_uses_defaults_and_disables_thinking(self) -> None:
        client = build_writer_client_from_env({ENV_WRITER_ENABLED: "true"})

        self.assertIsNotNone(client)
        assert client is not None  # 便于类型检查
        self.assertEqual(client.model, DEFAULT_WRITER_MODEL)
        self.assertEqual(client.base_url, DEFAULT_WRITER_BASE_URL)
        self.assertEqual(client.api_key, DEFAULT_WRITER_API_KEY)
        self.assertEqual(client.timeout, DEFAULT_WRITER_TIMEOUT)
        self.assertEqual(client.extra_body, DISABLE_THINK_EXTRA_BODY)
        self.assertIsNone(client.temperature)

    def test_enabled_client_honours_env(self) -> None:
        client = build_writer_client_from_env(
            {
                ENV_WRITER_ENABLED: "true",
                ENV_WRITER_MODEL: "qwen3:8b",
                ENV_WRITER_BASE_URL: "http://127.0.0.1:1234/v1",
                ENV_WRITER_API_KEY: "local-key",
                ENV_WRITER_TIMEOUT: "900",
            }
        )

        assert client is not None
        self.assertEqual(client.model, "qwen3:8b")
        self.assertEqual(client.base_url, "http://127.0.0.1:1234/v1")
        self.assertEqual(client.api_key, "local-key")
        self.assertEqual(client.timeout, 900.0)

    def test_thinking_kept_when_disable_think_false(self) -> None:
        client = build_writer_client_from_env(
            {ENV_WRITER_ENABLED: "true", ENV_WRITER_DISABLE_THINK: "false"}
        )

        assert client is not None
        self.assertIsNone(client.extra_body)


if __name__ == "__main__":
    unittest.main()
