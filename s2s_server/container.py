"""Dependency-injection container for s2s_server.

The :class:`Container` is a simple, dependency-free DI container that builds
and caches the three pipeline factories (ASR, LLM, TTS) from
:class:`~s2s_server.config.ServerSettings`.  One container instance is
created at application startup and lives for the lifetime of the process.

Each incoming WebSocket connection calls :meth:`Container.new_orchestrator`
to get a fresh, isolated :class:`~s2s.orchestrator.Orchestrator` instance.
Factories are shared across connections (stateless, thread-safe).
"""

from __future__ import annotations

from functools import cached_property

from s2s import asr
from s2s import dialogue
from s2s import tts
from s2s.asr.dashscope import DashscopeParaformer
from s2s.dialogue.openai import OpenAIChatCompletion
from s2s.orchestrator import Orchestrator
from s2s.tts.dashscope import DashscopeCosyvoice
from s2s_server.config import ServerSettings


class Container:
    """Builds and caches pipeline factories; creates per-connection orchestrators.

    Args:
        settings: Validated :class:`~s2s_server.config.ServerSettings`.
    """

    def __init__(self, settings: ServerSettings) -> None:
        self._s = settings

    @cached_property
    def asr_factory(self) -> asr.ASR:
        """Shared ASR factory (Dashscope Paraformer)."""
        cfg = self._s.asr
        return DashscopeParaformer(
            api_key=cfg.api_key,
            model=cfg.model,
            fmt=cfg.fmt,
            sample_rate=cfg.sample_rate,
            language_hints=cfg.language_hints,
            disfluency_removal_enabled=cfg.disfluency_removal_enabled,
            semantic_punctuation=cfg.semantic_punctuation,
            max_sentence_silence=cfg.max_sentence_silence,
            itn=cfg.itn,
            workspace=cfg.workspace,
        )

    @cached_property
    def llm_factory(self) -> dialogue.Dialogue:
        """Shared LLM factory (OpenAI-compatible)."""
        cfg = self._s.llm
        return OpenAIChatCompletion(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
            system_prompt=cfg.system_prompt,
            max_history=cfg.max_history,
            temperature=cfg.temperature,
            max_completion_tokens=cfg.max_completion_tokens,
            top_p=cfg.top_p,
            frequency_penalty=cfg.frequency_penalty,
            presence_penalty=cfg.presence_penalty,
        )

    @cached_property
    def tts_factory(self) -> tts.TTS:
        """Shared TTS factory (Dashscope Cosyvoice)."""
        cfg = self._s.tts
        return DashscopeCosyvoice(
            api_key=cfg.api_key,
            model=cfg.model,
            voice=cfg.voice,
            fmt=cfg.fmt,
            sample_rate=cfg.sample_rate,
            volume=cfg.volume,
            rate=cfg.rate,
            pitch=cfg.pitch,
            workspace=cfg.workspace,
        )

    def new_orchestrator(self) -> Orchestrator:
        """Create a fresh :class:`~s2s.orchestrator.Orchestrator` for one
        connection.

        Factories are shared; the orchestrator (and its per-turn workers) are
        isolated to the connection.
        """
        orc_cfg = self._s.orchestrator
        return Orchestrator(
            self.asr_factory,
            self.llm_factory,
            self.tts_factory,
            interrupt=orc_cfg.interrupt,
            asr_max_retries=orc_cfg.asr_max_retries,
            dialogue_max_retries=orc_cfg.dialogue_max_retries,
            tts_max_retries=orc_cfg.tts_max_retries,
            debounce_after_tts=orc_cfg.debounce_after_tts,
            max_history=orc_cfg.max_history,
        )
