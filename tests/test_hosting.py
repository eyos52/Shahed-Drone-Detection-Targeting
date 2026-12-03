"""Web upload checks; inference is mocked and no model is executed."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import server  # noqa: E402


class HostingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        model = root / "models" / "test.pt"
        model.parent.mkdir()
        model.touch()
        for name, value in {
            "ROOT": root,
            "MODEL_PATH": model,
            "UPLOAD_DIR": root / "outputs" / "uploads",
            "DETECTIONS_DIR": root / "outputs" / "detections",
            "VIDEO_OUTPUT_DIR": root / "outputs" / "videos",
            "USE_SLURM": False,
        }.items():
            patcher = patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = server.app.test_client()

    def upload(self, contents=b"test video", filename="clip.mp4"):
        return self.client.post("/api/infer", data={
            "video": (io.BytesIO(contents), filename),
        })

    def test_dashboard_assets_and_health(self):
        for path in ("/", "/app.js", "/styles.css"):
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
        health = self.client.get("/api/health").get_json()
        self.assertTrue(health["ok"])
        self.assertTrue(health["model_exists"])

    def test_same_filename_uploads_do_not_overwrite(self):
        with patch.object(server, "run_inference", side_effect=lambda **kwargs: (
            {"detections": [], "video": kwargs["video_path"].name}, None
        )):
            first = self.upload(b"first video")
            second = self.upload(b"second video")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        first_payload, second_payload = first.get_json(), second.get_json()
        self.assertEqual(first_payload["video"], "clip.mp4")
        self.assertEqual(second_payload["video"], "clip.mp4")
        self.assertNotEqual(first_payload["video_url"], second_payload["video_url"])
        self.assertNotEqual(first_payload["json_path"], second_payload["json_path"])
        with self.client.get(first_payload["video_url"]) as response:
            self.assertEqual(response.data, b"first video")
        with self.client.get(second_payload["video_url"]) as response:
            self.assertEqual(response.data, b"second video")
        self.assertTrue((server.ROOT / first_payload["json_path"]).is_file())

    def test_upload_limit_returns_json_and_releases_lock(self):
        with patch.dict(server.app.config, {"MAX_CONTENT_LENGTH": 1024}):
            response = self.upload(b"x" * 2048)
        self.assertEqual(response.status_code, 413)
        self.assertIn("too large", response.get_json()["error"])
        self.assertFalse(server.INFERENCE_LOCK.locked())

    def test_busy_worker_rejects_upload_but_health_still_works(self):
        server.INFERENCE_LOCK.acquire()
        try:
            self.assertEqual(self.upload().status_code, 429)
            self.assertEqual(self.client.get("/api/health").status_code, 200)
        finally:
            server.INFERENCE_LOCK.release()

    def test_inference_failure_releases_lock(self):
        with patch.object(server, "run_inference", side_effect=RuntimeError("test failure")):
            self.assertEqual(self.upload().status_code, 500)
        self.assertFalse(server.INFERENCE_LOCK.locked())

    def test_missing_video(self):
        self.assertEqual(self.client.post("/api/infer").status_code, 400)
        self.assertFalse(server.INFERENCE_LOCK.locked())

    def test_missing_model_error_uses_configured_path(self):
        server.MODEL_PATH.unlink()
        response = self.upload()
        self.assertEqual(response.status_code, 400)
        self.assertIn("models/test.pt", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
