from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from main import VoxPasteError, build_provider


class GreenPTTest(TestCase):
    @patch.dict("os.environ", {"GREENPT_API_KEY": "test-key"}, clear=True)
    @patch("main.httpx.post")
    def test_transcribe(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "results": {"channels": [{"alternatives": [{"transcript": "hello"}]}]}
        }
        provider = build_provider("greenpt", Path(".env"))
        self.assertEqual(provider.transcribe(b"audio"), "hello")
        post.assert_called_once_with(
            "https://api.greenpt.ai/v1/listen?model=green-s",
            content=b"audio",
            headers={"Authorization": "Token test-key", "Content-Type": "audio/wav"},
            timeout=120.0,
        )

    @patch.dict("os.environ", {"DEEPGRAM_API_KEY": "other-key"}, clear=True)
    def test_does_not_reuse_deepgram_key(self):
        with self.assertRaisesRegex(VoxPasteError, "GREENPT_API_KEY"):
            build_provider("greenpt", Path(".env"))
