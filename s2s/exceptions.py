from __future__ import annotations


class S2SError(Exception):
    """Base class for all s2s-proxy errors."""


class ComponentUnavailableError(S2SError):
    """A pipeline component exhausted its retries and cannot recover.

    Propagating this error is *fatal* — the session must be torn down.
    Continuing with a broken component would produce incoherent output.
    """


class ASRUnavailableError(ComponentUnavailableError):
    """ASR failed after all retry attempts.

    Further audio processing is impossible; the session must end.
    """


class DialogueUnavailableError(ComponentUnavailableError):
    """Dialogue (LLM) failed after all retry attempts.

    Because conversation history lives in-session, losing the Dialogue
    component is unrecoverable without losing context. The session must end.
    """


class TTSError(S2SError):
    """TTS synthesis failed for the current turn.

    Non-fatal — the orchestrator logs the failure, skips audio for this
    turn, and the session continues normally.
    """
