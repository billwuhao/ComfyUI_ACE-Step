import json
import unittest

from minimax_music_client import (
    MINIMAX_MUSIC_ENDPOINTS,
    MiniMaxMusicClient,
    MiniMaxMusicError,
    build_audio_setting,
    build_cover_payload,
    build_generation_payload,
)


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.body


class QueueOpener:
    def __init__(self, bodies):
        self.bodies = list(bodies)
        self.targets = []

    def __call__(self, target, timeout):
        self.targets.append(target)
        return FakeResponse(self.bodies.pop(0))


class MiniMaxMusicClientTests(unittest.TestCase):
    def setUp(self):
        self.audio_setting = build_audio_setting(44100, 256000, "wav")

    def test_generation_payload_covers_supported_fields(self):
        payload = build_generation_payload(
            model="music-3.0",
            prompt="Ambient electronic",
            lyrics="[Verse]\nHello",
            stream=False,
            output_format="hex",
            audio_setting=self.audio_setting,
            lyrics_optimizer=True,
            is_instrumental=False,
        )
        self.assertEqual(
            set(payload),
            {
                "model",
                "prompt",
                "lyrics",
                "stream",
                "output_format",
                "audio_setting",
                "lyrics_optimizer",
                "is_instrumental",
            },
        )

    def test_cover_payload_accepts_each_reference_field(self):
        for field in ("audio_url", "audio_base64", "cover_feature_id"):
            payload = build_cover_payload(
                model="music-cover",
                prompt="Acoustic cover",
                lyrics="",
                stream=False,
                output_format="url",
                audio_setting=self.audio_setting,
                **{field: "value"},
            )
            self.assertEqual(payload[field], "value")

    def test_hex_response_is_decoded(self):
        response = {
            "data": {"audio": "52494646", "status": 2},
            "extra_info": {"music_sample_rate": 44100, "music_channel": 2},
            "base_resp": {"status_code": 0},
        }
        opener = QueueOpener([json.dumps(response).encode("utf-8")])
        client = MiniMaxMusicClient("key", opener=opener)
        payload = build_generation_payload(
            "music-2.6", "Prompt", "Lyrics", False, "hex", self.audio_setting, False, False
        )

        result = client.generate(payload)

        self.assertEqual(result.audio, b"RIFF")
        self.assertEqual(opener.targets[0].full_url, MINIMAX_MUSIC_ENDPOINTS["global_en"])
        self.assertEqual(opener.targets[0].get_header("Authorization"), "Bearer key")

    def test_url_response_uses_regional_endpoint_and_downloads_audio(self):
        response = {
            "data": {"audio": "https://example.invalid/music.wav", "status": 2},
            "base_resp": {"status_code": 0},
        }
        opener = QueueOpener(
            [json.dumps(response).encode("utf-8"), b"downloaded-audio"]
        )
        client = MiniMaxMusicClient("key", region="cn_zh", opener=opener)
        payload = build_cover_payload(
            "music-cover",
            "Cover prompt",
            "",
            False,
            "url",
            self.audio_setting,
            audio_url="https://example.invalid/reference.wav",
        )

        result = client.generate(payload)

        self.assertEqual(result.audio, b"downloaded-audio")
        self.assertEqual(opener.targets[0].full_url, MINIMAX_MUSIC_ENDPOINTS["cn_zh"])
        self.assertEqual(opener.targets[1], "https://example.invalid/music.wav")

    def test_stream_chunks_are_combined(self):
        body = b"\n".join(
            [
                b'data: {"data":{"audio":"5249","status":1},"base_resp":{"status_code":0}}',
                b'data: {"data":{"audio":"4646","status":2},"base_resp":{"status_code":0}}',
                b"data: [DONE]",
            ]
        )
        client = MiniMaxMusicClient("key", opener=QueueOpener([body]))
        payload = build_generation_payload(
            "music-3.0", "Prompt", "Lyrics", True, "hex", self.audio_setting, False, False
        )

        result = client.generate(payload)

        self.assertEqual(result.audio, b"RIFF")

    def test_api_errors_are_reported(self):
        response = {
            "data": {"status": 2},
            "base_resp": {"status_code": 1001, "status_msg": "invalid request"},
        }
        client = MiniMaxMusicClient(
            "key", opener=QueueOpener([json.dumps(response).encode("utf-8")])
        )
        payload = build_generation_payload(
            "music-3.0", "Prompt", "Lyrics", False, "hex", self.audio_setting, False, False
        )

        with self.assertRaises(MiniMaxMusicError):
            client.generate(payload)


if __name__ == "__main__":
    unittest.main()
