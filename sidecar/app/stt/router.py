"""Streaming STT provider configuration & privacy guardrails (P01-A verified)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class STTProviderSpec:
    provider: str
    model: str
    endpoint: str
    mip_opt_out: bool = True


DEFAULT_STT_CHAIN: tuple[STTProviderSpec, ...] = (
    STTProviderSpec(
        provider="deepgram",
        model="flux-general-en",
        endpoint="wss://api.deepgram.com/v2/listen",
        mip_opt_out=True,
    ),
    STTProviderSpec(
        provider="deepgram",
        model="nova-3",
        endpoint="wss://api.deepgram.com/v1/listen?mip_opt_out=true",
        mip_opt_out=True,
    ),
    STTProviderSpec(
        provider="assemblyai",
        model="assemblyai-stt-3-7-realtime",
        endpoint="wss://streaming.assemblyai.com/v3/ws",
        mip_opt_out=True,
    ),
)
