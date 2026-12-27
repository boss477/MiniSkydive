"""Explicit final WebSocket ASR results supersede partial hypotheses."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import WebSocketStreamingASR
from skydive_agent.config import ASRConfig, AgentConfig, AppConfig, VADConfig


class _FakeWebSocket:
    def __init__(self, messages):
        self.messages = messages
        self.sent = []
        self.closed = False

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        self.closed = True

    async def __aiter__(self):
        for message in self.messages:
            yield json.dumps(message)


def _backend(messages):
    ws = _FakeWebSocket(messages)

    async def connect(url, headers):
        return ws

    return WebSocketStreamingASR(
        ASRConfig(mode="ws", api_key_cleared=True), connect=connect
    ), ws


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        ([{"partial": "show the clock"}, {"text": "", "is_final": True}], ""),
        ([{"partial": "show the clock"}, {"text": "  ", "is_final": True}], ""),
        ([{"partial": "show the clock"}, {"type": "final", "text": ""}], ""),
        ([{"partial": "show the clock"}, {"text": "<|NEUTRAL|>", "is_final": True}], ""),
        ([{"text": "first segment", "is_final": True},
          {"partial": "show the clock"}, {"text": "", "is_final": True}], "first segment"),
        ([{"text": "first segment", "is_final": True},
          {"partial": "show the clock"}, {"text": "", "is_final": True},
          {"text": "last segment", "is_final": True}], "first segment last segment"),
        ([{"partial": "show the clock"}, {"text": "show the date", "is_final": True}], "show the date"),
        ([{"text": "", "is_final": True}], ""),
        ([{"partial": "show the clock"}], "show the clock"),
        ([{"partial": "show the clock"}, {"type": "final"}], "show the clock"),
        ([{"partial": "show the clock"}, {"text": "", "is_final": False}], "show the clock"),
    ],
)
def test_ws_transcribe_respects_explicit_empty_final(messages, expected):
    async def check():
        asr, ws = _backend(messages)
        pcm = bytes(320)
        result = await asr.transcribe(pcm, 16000)
        assert result.is_final
        assert result.text == expected
        assert ws.sent == [pcm, json.dumps({"type": "eof"})]
        assert ws.closed

    asyncio.run(check())


@pytest.mark.parametrize("final_text", ["", "show the date"])
def test_ws_final_controls_voice_task_submission(tmp_path, final_text):
    async def check():
        asr, _ = _backend([
            {"partial": "show the clock"},
            {"text": final_text, "is_final": True, "speech_final": True},
        ])
        cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True))
        cfg.context.runs_dir = str(tmp_path)
        session = SkydiveAppSession(None, SkyDiveRuntime(cfg, llm=object(), asr=asr))
        session.emit = AsyncMock()
        session._start_task = AsyncMock()
        session._spawn_asr_job(bytes(320))
        await asyncio.gather(*session._asr_tasks)
        finals = [
            call.kwargs["text"]
            for call in session.emit.await_args_list
            if call.args == ("live.transcript",) and call.kwargs.get("final")
        ]
        if final_text:
            assert finals == [final_text]
            session._start_task.assert_awaited_once_with(final_text, source="voice")
        else:
            assert finals == []
            session._start_task.assert_not_awaited()

    asyncio.run(check())
