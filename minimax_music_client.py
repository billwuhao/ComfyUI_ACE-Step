import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional
from urllib import error, request


MINIMAX_MUSIC_ENDPOINTS = {
    "global_en": "https://api.minimax.io/v1/music_generation",
    "cn_zh": "https://api.minimaxi.com/v1/music_generation",
}

MINIMAX_MUSIC_GENERATION_MODELS = (
    "music-3.0",
    "music-2.6",
    "music-3.0-free",
    "music-2.6-free",
)

MINIMAX_MUSIC_COVER_MODELS = (
    "music-cover",
    "music-cover-free",
)

MINIMAX_MUSIC_OUTPUT_FORMATS = ("hex", "url")
MINIMAX_MUSIC_AUDIO_FORMATS = ("mp3", "wav", "pcm")
MINIMAX_MUSIC_SAMPLE_RATES = (16000, 24000, 32000, 44100)
MINIMAX_MUSIC_BITRATES = (32000, 64000, 128000, 256000)


class MiniMaxMusicError(RuntimeError):
    pass


@dataclass(frozen=True)
class MiniMaxMusicResult:
    audio: bytes
    audio_format: str
    sample_rate: int
    channels: int
    metadata: Dict[str, Any]


def build_audio_setting(sample_rate: int, bitrate: int, audio_format: str) -> Dict[str, Any]:
    if sample_rate not in MINIMAX_MUSIC_SAMPLE_RATES:
        raise ValueError(f"Unsupported sample rate: {sample_rate}")
    if bitrate not in MINIMAX_MUSIC_BITRATES:
        raise ValueError(f"Unsupported bitrate: {bitrate}")
    if audio_format not in MINIMAX_MUSIC_AUDIO_FORMATS:
        raise ValueError(f"Unsupported audio format: {audio_format}")
    return {
        "sample_rate": sample_rate,
        "bitrate": bitrate,
        "format": audio_format,
    }


def _validate_output(stream: bool, output_format: str) -> None:
    if output_format not in MINIMAX_MUSIC_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format: {output_format}")
    if stream and output_format != "hex":
        raise ValueError("Streaming music generation requires hex output")


def build_generation_payload(
    model: str,
    prompt: str,
    lyrics: str,
    stream: bool,
    output_format: str,
    audio_setting: Dict[str, Any],
    lyrics_optimizer: bool,
    is_instrumental: bool,
) -> Dict[str, Any]:
    if model not in MINIMAX_MUSIC_GENERATION_MODELS:
        raise ValueError(f"Unsupported generation model: {model}")
    _validate_output(stream, output_format)
    return {
        "model": model,
        "prompt": prompt,
        "lyrics": lyrics,
        "stream": stream,
        "output_format": output_format,
        "audio_setting": audio_setting,
        "lyrics_optimizer": lyrics_optimizer,
        "is_instrumental": is_instrumental,
    }


def build_cover_payload(
    model: str,
    prompt: str,
    lyrics: str,
    stream: bool,
    output_format: str,
    audio_setting: Dict[str, Any],
    audio_url: str = "",
    audio_base64: str = "",
    cover_feature_id: str = "",
) -> Dict[str, Any]:
    if model not in MINIMAX_MUSIC_COVER_MODELS:
        raise ValueError(f"Unsupported cover model: {model}")
    _validate_output(stream, output_format)

    sources = {
        "audio_url": audio_url.strip(),
        "audio_base64": audio_base64.strip(),
        "cover_feature_id": cover_feature_id.strip(),
    }
    selected = {key: value for key, value in sources.items() if value}
    if len(selected) != 1:
        raise ValueError(
            "Provide exactly one of reference audio, audio URL, or cover feature ID"
        )

    payload = {
        "model": model,
        "prompt": prompt,
        "lyrics": lyrics,
        "stream": stream,
        "output_format": output_format,
        "audio_setting": audio_setting,
    }
    payload.update(selected)
    return payload


class MiniMaxMusicClient:
    def __init__(
        self,
        api_key: str,
        region: str = "global_en",
        timeout: int = 300,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not api_key:
            raise ValueError("MiniMax API key is required")
        if region not in MINIMAX_MUSIC_ENDPOINTS:
            raise ValueError(f"Unsupported MiniMax region: {region}")
        self.api_key = api_key
        self.endpoint = MINIMAX_MUSIC_ENDPOINTS[region]
        self.timeout = timeout
        self._open = opener or request.urlopen

    def generate(self, payload: Dict[str, Any]) -> MiniMaxMusicResult:
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        response_body = self._read(req)
        if payload.get("stream"):
            response_data = self._parse_stream(response_body)
        else:
            response_data = self._parse_json(response_body)
        return self._to_result(response_data, payload)

    def _read(self, target: Any) -> bytes:
        try:
            with self._open(target, timeout=self.timeout) as response:
                return response.read()
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise MiniMaxMusicError(
                f"MiniMax music request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except error.URLError as exc:
            raise MiniMaxMusicError(f"MiniMax music request failed: {exc.reason}") from exc

    @staticmethod
    def _parse_json(body: bytes) -> Dict[str, Any]:
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MiniMaxMusicError("MiniMax music returned invalid JSON") from exc

    def _parse_stream(self, body: bytes) -> Dict[str, Any]:
        try:
            parsed = self._parse_json(body)
            if isinstance(parsed, dict):
                return parsed
        except MiniMaxMusicError:
            pass

        chunks = []
        last_response: Dict[str, Any] = {}
        for raw_line in body.decode("utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MiniMaxMusicError("MiniMax music returned invalid stream data") from exc
            self._validate_base_response(item)
            audio_chunk = (item.get("data") or {}).get("audio")
            if audio_chunk:
                chunks.append(audio_chunk)
            last_response = item

        if not chunks or not last_response:
            raise MiniMaxMusicError("MiniMax music stream did not contain audio data")

        merged = dict(last_response)
        merged_data = dict(merged.get("data") or {})
        merged_data["audio"] = "".join(chunks)
        merged_data["status"] = 2
        merged["data"] = merged_data
        return merged

    @staticmethod
    def _validate_base_response(response_data: Dict[str, Any]) -> None:
        base_response = response_data.get("base_resp") or {}
        status_code = base_response.get("status_code")
        if status_code not in (None, 0):
            message = base_response.get("status_msg") or "unknown error"
            raise MiniMaxMusicError(
                f"MiniMax music API error {status_code}: {message}"
            )

    def _to_result(
        self, response_data: Dict[str, Any], payload: Dict[str, Any]
    ) -> MiniMaxMusicResult:
        self._validate_base_response(response_data)
        data = response_data.get("data") or {}
        if data.get("status") != 2:
            raise MiniMaxMusicError("MiniMax music generation did not complete")

        audio_value = data.get("audio")
        if not isinstance(audio_value, str) or not audio_value:
            raise MiniMaxMusicError("MiniMax music response did not contain audio")

        output_format = payload["output_format"]
        if output_format == "url":
            if not audio_value.startswith(("https://", "http://")):
                raise MiniMaxMusicError("MiniMax music response contained an invalid URL")
            audio = self._read(audio_value)
        else:
            try:
                audio = bytes.fromhex(audio_value)
            except ValueError as exc:
                raise MiniMaxMusicError(
                    "MiniMax music response contained invalid hex audio"
                ) from exc

        audio_setting = payload["audio_setting"]
        extra_info = response_data.get("extra_info") or {}
        sample_rate = int(
            extra_info.get("music_sample_rate") or audio_setting["sample_rate"]
        )
        channels = int(extra_info.get("music_channel") or 2)
        metadata = {
            "data": {"status": data.get("status")},
            "extra_info": extra_info,
            "base_resp": response_data.get("base_resp") or {},
        }
        return MiniMaxMusicResult(
            audio=audio,
            audio_format=audio_setting["format"],
            sample_rate=sample_rate,
            channels=channels,
            metadata=metadata,
        )
