"""CPU checks for the H3 join. No model load."""

import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_COMFY = os.environ.get("COMFY_ROOT", r"C:\Users\BrodskiTheGreat\comfyUI\comfyUI_3reinstall\ComfyUI")
if _COMFY not in sys.path:
    sys.path.insert(0, _COMFY)

from h3_latent import (  # noqa: E402
    HELD_LATENTS,
    LOCK_FRAMES,
    OVERLAP_AUDIO,
    audio_steps,
    extend_latents,
    frames_of,
    held_weight,
    latent_from_av,
    load_av,
    overlap_plan,
    strip_safetensors,
    save_av,
    scale_denoise_mask,
    step_ratio,
    trim_span,
    video_latents,
)


def _clip(frames, fill, width=8):
    t = video_latents(frames)
    audio_t = audio_steps(frames)
    video = torch.full((1, 24, t, 4, width), float(fill))
    audio = torch.full((1, 32, 2, audio_t), float(fill))
    return latent_from_av(video, audio)


class GridTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(video_latents(192), 57)
        self.assertEqual(audio_steps(192), 320)
        self.assertEqual(frames_of(57), 192)
        self.assertEqual(video_latents(39), 12)
        self.assertEqual(audio_steps(39), 65)
        self.assertEqual(frames_of(12), 39)
        self.assertEqual(video_latents(22), 7)
        self.assertEqual(frames_of(7), 22)

    def test_ramp(self):
        weights = [held_weight(i) for i in range(HELD_LATENTS)]
        self.assertEqual(weights, [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0])
        self.assertEqual([held_weight(i, 2) for i in range(2)], [0.25, 0.0])

    def test_overlap_plans(self):
        self.assertEqual(overlap_plan(5), {
            "frames": 5, "held_frames": 5, "held_latents": 2, "free_frames": 0, "audio_steps": 8,
        })
        self.assertEqual(overlap_plan(22), {
            "frames": 22, "held_frames": 22, "held_latents": 7, "free_frames": 0, "audio_steps": 37,
        })
        self.assertEqual(overlap_plan(39)["free_frames"], 17)
        self.assertEqual(overlap_plan(56), {
            "frames": 56, "held_frames": 22, "held_latents": 7, "free_frames": 34, "audio_steps": 93,
        })


class ExtendTest(unittest.TestCase):
    def test_paste_on_192(self):
        previous = _clip(192, 7)
        new = _clip(192, 3)
        video, audio, video_mask, audio_mask, info = extend_latents(new["samples"], previous["samples"])

        self.assertEqual(info["src_latent"], 45)
        self.assertTrue(torch.equal(video[:, :, :7], previous["samples"].unbind()[0][:, :, 45:52]))
        self.assertTrue(torch.equal(video[:, :, 7:12], new["samples"].unbind()[0][:, :, 7:12]))
        self.assertTrue(torch.equal(video[:, :, 12:], new["samples"].unbind()[0][:, :, 12:]))

        for i, weight in enumerate([1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]):
            self.assertTrue(torch.allclose(video_mask[:, :, i], torch.full_like(video_mask[:, :, i], weight)))
        self.assertTrue(torch.equal(video_mask[:, :, 7:], torch.ones_like(video_mask[:, :, 7:])))

        self.assertEqual(info["audio_steps"], OVERLAP_AUDIO)
        self.assertEqual(info["audio_src"], 255)
        prev_audio = previous["samples"].unbind()[1]
        new_audio = new["samples"].unbind()[1]
        self.assertTrue(torch.equal(audio[..., :65], prev_audio[..., 255:320]))
        self.assertTrue(torch.equal(audio[..., 65:], new_audio[..., 65:]))
        self.assertTrue(torch.equal(audio_mask[..., :65], torch.zeros_like(audio_mask[..., :65])))
        self.assertTrue(torch.equal(audio_mask[..., 65:], torch.ones_like(audio_mask[..., 65:])))

    def test_shorter_previous_clip(self):
        previous = _clip(141, 9)
        new = _clip(192, 1)
        video, audio, _vm, _am, info = extend_latents(new["samples"], previous["samples"])
        self.assertEqual(info["src_latent"], 30)
        self.assertEqual(info["audio_src"], 170)
        self.assertTrue(torch.equal(video[:, :, :7], previous["samples"].unbind()[0][:, :, 30:37]))
        self.assertTrue(torch.equal(audio[..., :65], previous["samples"].unbind()[1][..., 170:235]))

    def test_other_windows_on_192(self):
        previous = _clip(192, 7)
        new = _clip(192, 3)
        prev_video = previous["samples"].unbind()[0]
        prev_audio = previous["samples"].unbind()[1]
        cases = {
            5: {"src": 55, "held": 2, "audio_src": 312, "audio_steps": 8, "mask": [0.25, 0.0]},
            22: {"src": 50, "held": 7, "audio_src": 283, "audio_steps": 37, "mask": [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]},
            56: {"src": 40, "held": 7, "audio_src": 227, "audio_steps": 93, "mask": [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]},
        }
        for overlap, expect in cases.items():
            video, audio, video_mask, _audio_mask, info = extend_latents(
                new["samples"], previous["samples"], overlap=overlap
            )
            src, held = expect["src"], expect["held"]
            self.assertEqual(info["src_latent"], src, overlap)
            self.assertEqual(info["audio_src"], expect["audio_src"], overlap)
            self.assertEqual(info["audio_steps"], expect["audio_steps"], overlap)
            self.assertTrue(torch.equal(video[:, :, :held], prev_video[:, :, src:src + held]))
            self.assertTrue(torch.equal(video[:, :, held:], new["samples"].unbind()[0][:, :, held:]))
            for i, weight in enumerate(expect["mask"]):
                self.assertTrue(torch.allclose(video_mask[:, :, i], torch.full_like(video_mask[:, :, i], weight)))
            self.assertTrue(torch.equal(video_mask[:, :, held:], torch.ones_like(video_mask[:, :, held:])))
            steps = expect["audio_steps"]
            self.assertTrue(torch.equal(audio[..., :steps], prev_audio[..., expect["audio_src"]:expect["audio_src"] + steps]))

    def test_window_longer_than_clip(self):
        with self.assertRaises(ValueError) as caught:
            extend_latents(_clip(39, 1)["samples"], _clip(39, 1)["samples"], overlap=56)
        self.assertIn("at least 56", str(caught.exception))

    def test_width_mismatch(self):
        previous = _clip(192, 1, width=8)
        new = _clip(192, 1, width=10)
        with self.assertRaises(ValueError) as caught:
            extend_latents(new["samples"], previous["samples"])
        self.assertIn("differ", str(caught.exception))


class StepScaleTest(unittest.TestCase):
    def test_ratio_scales_held_only(self):
        _video, _audio, video_mask, audio_mask, _info = extend_latents(
            _clip(192, 3)["samples"], _clip(192, 7)["samples"]
        )
        shapes = [tuple(video_mask.shape), tuple(audio_mask.shape)]
        import comfy.utils
        packed, _ = comfy.utils.pack_latents([video_mask, audio_mask])
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        self.assertAlmostEqual(step_ratio(torch.tensor(1.0), sigmas), 0.5)

        class Model:
            latent_shapes = shapes

        scaled = scale_denoise_mask(packed, step_ratio(torch.tensor(1.0), sigmas), Model.latent_shapes)
        parts = comfy.utils.unpack_latents(scaled, shapes)
        self.assertTrue(torch.allclose(parts[0][:, :, 0], torch.full_like(parts[0][:, :, 0], 0.5)))
        self.assertTrue(torch.allclose(parts[0][:, :, 3], torch.full_like(parts[0][:, :, 3], 0.375)))
        self.assertTrue(torch.equal(parts[0][:, :, 6], torch.zeros_like(parts[0][:, :, 6])))
        self.assertTrue(torch.equal(parts[0][:, :, 7], torch.ones_like(parts[0][:, :, 7])))
        self.assertTrue(torch.equal(parts[1][..., :65], torch.zeros_like(parts[1][..., :65])))


class SaveLoadTest(unittest.TestCase):
    def test_roundtrip(self):
        video = torch.arange(2 * 24 * 12 * 2 * 2, dtype=torch.float32).reshape(2, 24, 12, 2, 2)
        audio = torch.arange(2 * 32 * 2 * 65, dtype=torch.float32).reshape(2, 32, 2, 65)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "clip.safetensors")
            save_av(path, video, audio)
            loaded_v, loaded_a = load_av(path)
        self.assertTrue(torch.equal(loaded_v, video))
        self.assertTrue(torch.equal(loaded_a, audio))
        self.assertEqual(strip_safetensors("cherry_h3/clip_00001.safetensors"), "cherry_h3/clip_00001")
        self.assertEqual(strip_safetensors("cherry_h3/clip_00001_.safetensors"), "cherry_h3/clip_00001_")
        self.assertEqual(strip_safetensors("cherry_h3/Clip.SAFETENSORS"), "cherry_h3/Clip")
        latent = latent_from_av(loaded_v, loaded_a)
        self.assertTrue(latent["samples"].is_nested)
        self.assertNotIn("noise_mask", latent)


class TrimTest(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(trim_span("first clip", 192), (0, 17))
        self.assertEqual(trim_span("middle", 192), (22, 17))
        self.assertEqual(trim_span("last clip", 192), (LOCK_FRAMES, 0))
        self.assertEqual(trim_span("last clip", 192, 5), (5, 0))
        self.assertEqual(trim_span("first clip", 192, 22), (0, 0))
        self.assertEqual(trim_span("middle", 192, 56), (22, 34))


if __name__ == "__main__":
    unittest.main()
