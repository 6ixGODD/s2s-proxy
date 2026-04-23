"""Configuration for s2s_server, backed by pydantic-settings.

Priority order (highest → lowest):

    CLI flags > environment variables > .env file > config file > defaults

Environment variables use ``__`` as a nesting separator.  A ``S2S_`` prefix
is applied to all top-level keys to avoid collisions::

    S2S_HOST=0.0.0.0
    S2S_PORT=8000
    S2S_ASR__API_KEY=sk-...
    S2S_LLM__MODEL=qwen-max-latest
    S2S_ORCHESTRATOR__INTERRUPT=false

A YAML or JSON config file can be provided via the ``--config`` CLI flag.
Environment variables still override values in the config file.
"""

from __future__ import annotations

from pathlib import Path
import typing as t

from pydantic import BaseModel
from pydantic import Field
from pydantic import model_validator
from pydantic_settings import BaseSettings
from pydantic_settings import JsonConfigSettingsSource
from pydantic_settings import PydanticBaseSettingsSource
from pydantic_settings import SettingsConfigDict
from pydantic_settings import YamlConfigSettingsSource

# ---------------------------------------------------------------------------
# Sub-settings (plain BaseModel — nested under ServerSettings)
# ---------------------------------------------------------------------------


class ASRSettings(BaseModel):
    """ASR provider configuration."""

    provider: t.Literal["dashscope"] = "dashscope"
    api_key: str
    model: str = "paraformer-realtime-v2"
    fmt: str = "pcm"
    sample_rate: int = 16000
    language_hints: list[str] | None = None
    disfluency_removal_enabled: bool | None = None
    semantic_punctuation: bool | None = None
    max_sentence_silence: int | None = None
    itn: bool | None = None
    workspace: str | None = None


class LLMSettings(BaseModel):
    """LLM / Dialogue provider configuration."""

    provider: t.Literal["openai"] = "openai"
    api_key: str
    model: str = "gpt-4o"
    base_url: str | None = None
    system_prompt: str = ""
    max_history: int = 20
    temperature: float | None = None
    max_completion_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None


class TTSSettings(BaseModel):
    """TTS provider configuration."""

    provider: t.Literal["dashscope"] = "dashscope"
    api_key: str
    model: str = "cosyvoice-v1"
    voice: str = "longxiaochun"
    fmt: str = "pcm"
    sample_rate: int = 16000
    volume: int | None = None
    rate: float | None = None
    pitch: float | None = None
    workspace: str | None = None


class OrchestratorSettings(BaseModel):
    """Turn orchestration configuration."""

    interrupt: bool = True
    """If ``True``, the AI stops speaking when the user starts talking."""
    debounce_after_tts: float = 1.5
    """Seconds to mute ASR after TTS completes (echo suppression, interrupt mode only)."""
    asr_max_retries: int = 3
    dialogue_max_retries: int = 2
    tts_max_retries: int = 2
    max_history: int = 20


class ServerSettings(BaseSettings):
    """Top-level server configuration.

    All fields can be set via environment variables using the ``S2S_`` prefix
    and ``__`` as the nesting separator, e.g.::

        S2S_ASR__API_KEY = sk - ...
        S2S_LLM__MODEL = qwen - max - latest
        S2S_ORCHESTRATOR__INTERRUPT = false
    """

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"
    workers: int = Field(default=1, ge=1)

    asr: ASRSettings = Field(default_factory=ASRSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    orchestrator: OrchestratorSettings = Field(default_factory=OrchestratorSettings)

    model_config = SettingsConfigDict(
        env_prefix="S2S_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _validate_log_level(self) -> ServerSettings:
        valid = {"debug", "info", "warning", "error", "critical"}
        if self.log_level.lower() not in valid:
            raise ValueError(f"log_level must be one of {valid}")
        return self

    @classmethod
    def customise_sources(
        cls,
        _settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, env_settings, dotenv_settings, file_secret_settings


# ---------------------------------------------------------------------------
# Public factory — used by the CLI to honour config-file + CLI-override order
# ---------------------------------------------------------------------------


def build_settings(config_path: Path | None = None, **cli_overrides: t.Any) -> ServerSettings:
    """Build :class:`ServerSettings` with the correct source priority.

    Priority (highest → lowest): CLI flags > env vars > .env > config file > defaults.

    Args:
        config_path: Optional YAML (``.yaml``/``.yml``) or JSON (``.json``) file.
        **cli_overrides: Top-level field overrides from CLI flags.  ``None``
            values are ignored so unset CLI flags don't clobber env/config.

    Raises:
        ValueError: Unsupported config file extension.
        FileNotFoundError: Config file path does not exist.
        pydantic.ValidationError: A setting fails validation.
    """
    file_source_cls: type[PydanticBaseSettingsSource] | None = None

    if config_path is not None:
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        if config_path.suffix in (".yaml", ".yml"):
            _path = config_path

            class _YamlSource(YamlConfigSettingsSource):
                def __init__(self, sc: type[BaseSettings]) -> None:
                    super().__init__(sc, yaml_file=_path)

            file_source_cls = _YamlSource
        elif config_path.suffix == ".json":
            _path = config_path

            class _JsonSource(JsonConfigSettingsSource):  # type: ignore[no-redef]
                def __init__(self, sc: type[BaseSettings]) -> None:
                    super().__init__(sc, json_file=_path)

            file_source_cls = _JsonSource
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix!r}. Use .yaml, .yml, or .json")

    if file_source_cls is not None:
        _captured = file_source_cls

        class _SettingsWithFile(ServerSettings):
            @classmethod
            def customise_sources(
                cls,
                _settings_cls: type[BaseSettings],
                init_settings: PydanticBaseSettingsSource,
                env_settings: PydanticBaseSettingsSource,
                dotenv_settings: PydanticBaseSettingsSource,
                file_secret_settings: PydanticBaseSettingsSource,
            ) -> tuple[PydanticBaseSettingsSource, ...]:
                return (
                    init_settings,  # CLI flags — highest priority
                    env_settings,  # env vars
                    dotenv_settings,  # .env file
                    _captured(_settings_cls),  # config file
                    file_secret_settings,
                )

        settings_cls_to_use: type[ServerSettings] = _SettingsWithFile
    else:
        settings_cls_to_use = ServerSettings

    filtered = {k: v for k, v in cli_overrides.items() if v is not None}
    return settings_cls_to_use(**filtered)
