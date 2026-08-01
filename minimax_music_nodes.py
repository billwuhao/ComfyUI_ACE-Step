import base64
import io
import json
import os
from typing import Any, Dict

import torch
import torchaudio

from .minimax_music_client import (
    MINIMAX_MUSIC_AUDIO_FORMATS,
    MINIMAX_MUSIC_BITRATES,
    MINIMAX_MUSIC_COVER_MODELS,
    MINIMAX_MUSIC_ENDPOINTS,
    MINIMAX_MUSIC_GENERATION_MODELS,
    MINIMAX_MUSIC_OUTPUT_FORMATS,
    MINIMAX_MUSIC_SAMPLE_RATES,
    MiniMaxMusicClient,
    MiniMaxMusicResult,
    build_audio_setting,
    build_cover_payload,
    build_generation_payload,
)


def _get_api_key(api_key: str) -> str:
    resolved = api_key.strip() or os.getenv("MINIMAX_API_KEY", "").strip()
    if not resolved:
        raise ValueError("Set MINIMAX_API_KEY or provide an API key")
    return resolved


def _decode_audio(result: MiniMaxMusicResult) -> Dict[str, Any]:
    if result.audio_format == "pcm":
        samples = torch.frombuffer(bytearray(result.audio), dtype=torch.int16)
        samples = samples.to(torch.float32) / 32768.0
        frame_count = samples.numel() // result.channels
        if frame_count == 0:
            raise ValueError("MiniMax returned empty PCM audio")
        samples = samples[: frame_count * result.channels]
        waveform = samples.reshape(frame_count, result.channels).transpose(0, 1)
        sample_rate = result.sample_rate
    else:
        waveform, sample_rate = torchaudio.load(
            io.BytesIO(result.audio), format=result.audio_format
        )
    return {
        "waveform": waveform.contiguous().unsqueeze(0),
        "sample_rate": sample_rate,
    }


def _encode_reference_audio(reference_audio: Dict[str, Any]) -> str:
    waveform = reference_audio["waveform"]
    if waveform.ndim == 3:
        waveform = waveform[0]
    sample_rate = int(reference_audio["sample_rate"])
    duration = waveform.shape[-1] / sample_rate
    if duration < 6 or duration > 360:
        raise ValueError("Reference audio must be between 6 and 360 seconds")

    buffer = io.BytesIO()
    torchaudio.save(buffer, waveform.cpu(), sample_rate, format="wav")
    audio = buffer.getvalue()
    if len(audio) > 50 * 1024 * 1024:
        raise ValueError("Reference audio must not exceed 50 MB")
    return base64.b64encode(audio).decode("ascii")


def _result_metadata(result: MiniMaxMusicResult) -> str:
    return json.dumps(result.metadata, ensure_ascii=True, indent=2)


class MiniMaxMusicGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "region": (list(MINIMAX_MUSIC_ENDPOINTS), {"default": "global_en"}),
                "model": (
                    list(MINIMAX_MUSIC_GENERATION_MODELS),
                    {"default": "music-3.0"},
                ),
                "api_key": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "lyrics": ("STRING", {"default": "", "multiline": True}),
                "stream": ("BOOLEAN", {"default": False}),
                "output_format": (
                    list(MINIMAX_MUSIC_OUTPUT_FORMATS),
                    {"default": "hex"},
                ),
                "sample_rate": (
                    [str(value) for value in MINIMAX_MUSIC_SAMPLE_RATES],
                    {"default": "44100"},
                ),
                "bitrate": (
                    [str(value) for value in MINIMAX_MUSIC_BITRATES],
                    {"default": "256000"},
                ),
                "audio_format": (
                    list(MINIMAX_MUSIC_AUDIO_FORMATS),
                    {"default": "mp3"},
                ),
                "lyrics_optimizer": ("BOOLEAN", {"default": False}),
                "is_instrumental": ("BOOLEAN", {"default": False}),
                "timeout": (
                    "INT",
                    {"default": 300, "min": 30, "max": 1800, "step": 10},
                ),
            }
        }

    CATEGORY = "MiniMax/Music"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("music", "response")
    FUNCTION = "generate"

    def generate(
        self,
        region: str,
        model: str,
        api_key: str,
        prompt: str,
        lyrics: str,
        stream: bool,
        output_format: str,
        sample_rate: str,
        bitrate: str,
        audio_format: str,
        lyrics_optimizer: bool,
        is_instrumental: bool,
        timeout: int,
    ):
        audio_setting = build_audio_setting(
            int(sample_rate), int(bitrate), audio_format
        )
        payload = build_generation_payload(
            model=model,
            prompt=prompt,
            lyrics=lyrics,
            stream=stream,
            output_format=output_format,
            audio_setting=audio_setting,
            lyrics_optimizer=lyrics_optimizer,
            is_instrumental=is_instrumental,
        )
        client = MiniMaxMusicClient(
            api_key=_get_api_key(api_key), region=region, timeout=timeout
        )
        result = client.generate(payload)
        return (_decode_audio(result), _result_metadata(result))


class MiniMaxMusicCover:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "region": (list(MINIMAX_MUSIC_ENDPOINTS), {"default": "global_en"}),
                "model": (
                    list(MINIMAX_MUSIC_COVER_MODELS),
                    {"default": "music-cover"},
                ),
                "api_key": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "stream": ("BOOLEAN", {"default": False}),
                "output_format": (
                    list(MINIMAX_MUSIC_OUTPUT_FORMATS),
                    {"default": "hex"},
                ),
                "sample_rate": (
                    [str(value) for value in MINIMAX_MUSIC_SAMPLE_RATES],
                    {"default": "44100"},
                ),
                "bitrate": (
                    [str(value) for value in MINIMAX_MUSIC_BITRATES],
                    {"default": "256000"},
                ),
                "audio_format": (
                    list(MINIMAX_MUSIC_AUDIO_FORMATS),
                    {"default": "mp3"},
                ),
                "timeout": (
                    "INT",
                    {"default": 300, "min": 30, "max": 1800, "step": 10},
                ),
            },
            "optional": {
                "lyrics": ("STRING", {"default": "", "multiline": True}),
                "reference_audio": ("AUDIO",),
                "audio_url": ("STRING", {"default": ""}),
                "cover_feature_id": ("STRING", {"default": ""}),
            },
        }

    CATEGORY = "MiniMax/Music"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("music", "response")
    FUNCTION = "cover"

    def cover(
        self,
        region: str,
        model: str,
        api_key: str,
        prompt: str,
        stream: bool,
        output_format: str,
        sample_rate: str,
        bitrate: str,
        audio_format: str,
        timeout: int,
        lyrics: str = "",
        reference_audio=None,
        audio_url: str = "",
        cover_feature_id: str = "",
    ):
        audio_base64 = (
            _encode_reference_audio(reference_audio) if reference_audio else ""
        )
        audio_setting = build_audio_setting(
            int(sample_rate), int(bitrate), audio_format
        )
        payload = build_cover_payload(
            model=model,
            prompt=prompt,
            lyrics=lyrics,
            stream=stream,
            output_format=output_format,
            audio_setting=audio_setting,
            audio_url=audio_url,
            audio_base64=audio_base64,
            cover_feature_id=cover_feature_id,
        )
        client = MiniMaxMusicClient(
            api_key=_get_api_key(api_key), region=region, timeout=timeout
        )
        result = client.generate(payload)
        return (_decode_audio(result), _result_metadata(result))
