import argparse
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from local_app import vanish_cam as app


def arguments(**overrides):
    values = dict(
        camera=0, width=960, height=540, fps=30.0, fullscreen=False,
        no_mirror=True, virtual_camera=None, virtual_backend=None, virtual_device=None,
        gesture_debug=False, mode="normal",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


class VirtualCameraTests(unittest.TestCase):
    def test_bgr_format_and_actual_frame_dimensions(self):
        camera = Mock(device="OBS Virtual Camera")
        module = SimpleNamespace(Camera=Mock(return_value=camera), PixelFormat=SimpleNamespace(BGR="BGR"))
        with patch.dict("sys.modules", pyvirtualcam=module):
            self.assertIs(app.open_virtual_camera(arguments(), 640, 480), camera)
        module.Camera.assert_called_once_with(
            width=640, height=480, fps=30.0, fmt="BGR", backend=None, device=None,
        )

    def test_unavailable_driver_auto_falls_back_but_explicit_mode_fails(self):
        module = SimpleNamespace(Camera=Mock(side_effect=RuntimeError("driver missing")),
                                 PixelFormat=SimpleNamespace(BGR="BGR"))
        with patch.dict("sys.modules", pyvirtualcam=module), patch("builtins.print"):
            self.assertIsNone(app.open_virtual_camera(arguments(), 640, 480))
            for options in (dict(virtual_camera=True), dict(virtual_backend="obs")):
                with self.assertRaisesRegex(RuntimeError, "driver missing"):
                    app.open_virtual_camera(arguments(**options), 640, 480)

    def test_disabled_camera_does_not_open_device(self):
        module = SimpleNamespace(Camera=Mock())
        with patch.dict("sys.modules", pyvirtualcam=module):
            self.assertIsNone(app.open_virtual_camera(arguments(virtual_camera=False), 640, 480))
        module.Camera.assert_not_called()

    def test_send_preserves_colors_and_handles_noncontiguous_frames(self):
        camera = Mock(width=40, height=24)
        frame = np.zeros((24, 40, 3), np.uint8)
        frame[:] = (10, 70, 200)  # BGR: do not swap red and blue.
        app.send_virtual_frame(camera, frame[:, ::-1])
        sent = camera.send.call_args.args[0]
        self.assertTrue(sent.flags.c_contiguous)
        np.testing.assert_array_equal(sent, frame)

    def test_send_resizes_if_input_resolution_changes(self):
        camera = Mock(width=40, height=24)
        app.send_virtual_frame(camera, np.full((48, 80, 3), 42, np.uint8))
        sent = camera.send.call_args.args[0]
        self.assertEqual(sent.shape, (24, 40, 3))
        self.assertTrue((sent == 42).all())


class VideoLoopTests(unittest.TestCase):
    def run_mock_video(self, send_error=None, gesture=("No_Hand", 0.0), manual_key="v"):
        capture = Mock()
        frames = [np.full((24, 40, 3), color, np.uint8)
                  for color in (10, 40, 40, 80, 120, 160)]
        frame_times = iter(zip((2.0, 4.0, 4.10, 4.36, 4.60, 6.0), frames))
        now = 0.0

        def read():
            nonlocal now
            now, frame = next(frame_times)
            return True, frame

        capture.read.side_effect = read
        segmenter, recognizer = Mock(), Mock()
        camera = Mock(width=40, height=24)
        camera.send.side_effect = send_error
        displayed = []
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "parse_args", return_value=arguments()))
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            mocks.enter_context(patch.object(app, "create_tasks", return_value=(segmenter, recognizer)))
            opening = mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=camera))
            mocks.enter_context(patch.object(app, "person_mask", return_value=np.ones((24, 40), np.float32)))
            gesture_results = iter((gesture, gesture))
            mocks.enter_context(patch.object(
                app, "recognize_gesture", side_effect=lambda *args: next(gesture_results, ("No_Hand", 0.0))
            ))
            mocks.enter_context(patch.object(app.time, "perf_counter", side_effect=lambda: now))
            mocks.enter_context(patch.object(app.cv2, "namedWindow"))
            mocks.enter_context(patch.object(app.cv2, "resizeWindow"))
            destroy = mocks.enter_context(patch.object(app.cv2, "destroyAllWindows"))
            mocks.enter_context(patch.object(app.cv2, "imshow", side_effect=lambda name, frame: displayed.append(frame.copy())))
            keys = (0, 0, ord(manual_key) if gesture[0] != "Victory" else 0, 0, 0, ord("q"))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=keys))
            mocks.enter_context(patch.object(app.cv2, "putText", side_effect=AssertionError("Overlay forbidden")))
            mocks.enter_context(patch("builtins.print"))
            if send_error is None:
                self.assertEqual(app.run(), 0)
            else:
                with self.assertRaisesRegex(RuntimeError, "send failed"):
                    app.run()
            opening.assert_called_once()
            self.assertEqual(opening.call_args.args[1:], (40, 24))
            capture.release.assert_called_once()
            segmenter.close.assert_called_once()
            recognizer.close.assert_called_once()
            camera.close.assert_called_once()
            destroy.assert_called_once()
        return frames, camera, displayed

    def test_preview_and_virtual_output_are_clean_in_all_phases(self):
        frames, camera, displayed = self.run_mock_video()
        self.assertEqual(len(displayed), 6)
        for sent, preview in zip(camera.send.call_args_list, displayed):
            np.testing.assert_array_equal(sent.args[0], preview)
        np.testing.assert_array_equal(displayed[0], frames[0])  # Calibration.
        np.testing.assert_array_equal(displayed[2], frames[2])  # Ready.
        np.testing.assert_array_equal(displayed[5], frames[1])  # Vanished: background only.

    def test_first_gesture_starts_dissolve_in_preview_and_virtual_output(self):
        frames, camera, displayed = self.run_mock_video(gesture=("Victory", 0.9))
        np.testing.assert_array_equal(camera.send.call_args_list[2].args[0], displayed[2])
        np.testing.assert_array_equal(displayed[3], frames[3])  # Hold just confirmed.
        self.assertTrue(np.any(displayed[4] != frames[4]))  # Animation in progress.
        self.assertTrue(np.any(displayed[4] != frames[1]))  # Not yet vanished.
        np.testing.assert_array_equal(displayed[5], frames[1])  # Animation complete.

    def test_goku_keyboard_effect_works_in_normal_mode(self):
        frames, camera, displayed = self.run_mock_video(manual_key="3")
        np.testing.assert_array_equal(displayed[-1], frames[1])

    def test_all_mode_remembers_goku_repeat_during_vanish(self):
        frame = np.full((24, 40, 3), 140, np.uint8)
        clean = np.full_like(frame, 30)
        schedule = iter([
            (4.0, clean), (4.1, frame), (4.36, frame), (4.40, frame),
            (4.49, frame), (4.53, frame), (4.79, frame), (4.90, frame),
            (5.15, frame), (5.41, frame), (5.52, frame),
        ])
        now = 0.0

        def read():
            nonlocal now
            now, image = next(schedule)
            return True, image

        def observe(image, timestamp, now, *, target):
            self.assertEqual(target, None if now <= 4.36 or now == 5.52 else "goku")
            if now in (4.40, 4.49):
                recognizer.active_effect = None
                return None, 0, None
            recognizer.active_effect = "goku"
            if now in (4.1, 4.53):
                return "goku_charging", 0.5, (20, 10)
            return "goku", 1.0, (20, 10)

        capture = Mock()
        capture.read.side_effect = read
        recognizer = Mock(last_hand_landmarks=[])
        recognizer.update.side_effect = observe
        preview = []
        with ExitStack() as mocks:
            for name, value in (
                ("parse_args", arguments(mode="all", virtual_camera=False, gesture_fps=30.0)),
                ("download_models", None), ("open_camera", capture),
                ("create_tasks", (Mock(), recognizer)), ("VanishSound", Mock()),
                ("person_mask", np.ones((24, 40), np.float32)),
            ):
                mocks.enter_context(patch.object(app, name, return_value=value))
            mocks.enter_context(patch.object(app.time, "perf_counter", side_effect=lambda: now))
            for name in ("namedWindow", "resizeWindow", "destroyAllWindows", "setWindowTitle"):
                mocks.enter_context(patch.object(app.cv2, name))
            mocks.enter_context(patch.object(app.cv2, "imshow", side_effect=lambda _, image: preview.append(image.copy())))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=[0] * 10 + [ord("q")]))
            report = mocks.enter_context(patch("builtins.print"))
            self.assertEqual(app.run(), 0)

        self.assertFalse(np.array_equal(preview[1], frame))  # Charging effect renders.
        np.testing.assert_array_equal(preview[7], clean)
        np.testing.assert_array_equal(preview[-1], frame)
        report.assert_any_call("[Reappearance] matching vanish gesture; returning with goku effect.")
        self.assertEqual(sum(call.args == ("[Vanish] goku gesture accepted.",)
                             for call in report.call_args_list), 1)

    def test_all_devices_close_on_send_error(self):
        self.run_mock_video(send_error=RuntimeError("send failed"))


if __name__ == "__main__":
    unittest.main()
