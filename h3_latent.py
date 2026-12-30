"""MiniMax H3 frame grid and the extend join.

A legal clip is 17n+5 pixel frames, which is 5n+2 video latents. The first
latent of every 17-frame cycle stands for 1 pixel frame and the next four
stand for 4 each. The overlap window is one of those legal lengths. 39 is
the default because it is the shortest window with an exact 40 Hz audio
length (a multiple of 3 frames at 24 fps).
"""

import math

import torch

FPS = 24
OVERLAP_CHOICES = (5, 22, 39, 56)
DEFAULT_OVERLAP = 39
ANCHOR_FRAMES = 22
ANCHOR_LATENTS = 7

OVERLAP_FRAMES = DEFAULT_OVERLAP
LOCK_FRAMES = ANCHOR_FRAMES
FREE_FRAMES = OVERLAP_FRAMES - ANCHOR_FRAMES
HELD_LATENTS = ANCHOR_LATENTS
OVERLAP_AUDIO = 65

VIDEO_KEY = "video"
AUDIO_KEY = "audio"


def video_latents(frames):
    """Video latent count for a legal H3 frame count. Matches Empty MiniMax H3 AV Latent."""
    frames = int(frames)
    if frames <= 5:
        return 2
    return ((frames - 5) // 17) * 5 + 2


def frames_of(latents):
    """Pixel frames covered by this many video latents, starting at frame 0."""
    latents = int(latents)
    if latents < 2 or (latents - 2) % 5 != 0:
        raise ValueError(f"H3 video latent count must be 5n+2, got {latents}.")
    return 17 * ((latents - 2) // 5) + 5


def is_legal_frames(frames):
    frames = int(frames)
    return frames >= 5 and (frames - 5) % 17 == 0


def audio_steps(frames):
    """40 Hz audio latents for this many 24 fps frames. Exact when frames is a multiple of 3."""
    frames = int(frames)
    product = frames * 5
    if product % 3 == 0:
        return product // 3
    return int(round(frames * 5 / 3))


def overlap_plan(frames):
    """Held anchor and free tail for one overlap window.

    The window is a legal clip length. The anchor is 22 frames when the window
    is that long, and the whole window when it is shorter. The rest is left
    empty for the model. Audio covers the whole window and is rounded unless
    the frame count is a multiple of 3.
    """
    frames = int(frames)
    if frames not in OVERLAP_CHOICES:
        raise ValueError(f"Overlap must be one of {OVERLAP_CHOICES}, got {frames}.")
    held_frames = min(ANCHOR_FRAMES, frames)
    return {
        "frames": frames,
        "held_frames": held_frames,
        "held_latents": video_latents(held_frames),
        "free_frames": frames - held_frames,
        "audio_steps": audio_steps(frames),
    }


def held_weight(index, held=HELD_LATENTS):
    """Noise on one held latent. 1 at the oldest, 0 at the join. The last four step 0.75, 0.5, 0.25, 0."""
    return min(1.0, (held - 1 - index) / 4.0)


def _shape(t):
    return tuple(int(x) for x in t.shape)


def _as_pair(samples, who):
    if not getattr(samples, "is_nested", False) or torch.is_tensor(samples):
        raise ValueError(f"{who}: expected a MiniMax H3 video+audio latent, got {type(samples).__name__}.")
    parts = list(samples.unbind())
    if len(parts) != 2:
        raise ValueError(f"{who}: expected video and audio, got {len(parts)} tensors.")
    video, audio = parts
    if video.ndim != 5 or audio.ndim != 4:
        raise ValueError(
            f"{who}: expected video [B, 24, T, H, W] and audio [B, 32, 2, T], "
            f"got {_shape(video)} and {_shape(audio)}."
        )
    return video, audio


def extend_latents(new_samples, previous_samples, who="Cherry Extend Latent", overlap=DEFAULT_OVERLAP):
    """Paste the previous tail onto the new latent and build the noise masks.

    Returns video, audio, video_mask, audio_mask, and a small info dict. The video
    mask is the softness ramp on the held latents and 1 everywhere else. The
    audio mask is 0 for the whole overlap window.
    """
    plan = overlap_plan(overlap)
    held = plan["held_latents"]
    new_v, new_a = _as_pair(new_samples, who)
    prev_v, prev_a = _as_pair(previous_samples, who)

    if new_v.shape[0] != prev_v.shape[0] or new_v.shape[1] != prev_v.shape[1] or new_v.shape[3:] != prev_v.shape[3:]:
        raise ValueError(
            f"{who}: previous video {_shape(prev_v)} and new video {_shape(new_v)} "
            "differ in batch, channels, height, or width."
        )
    if new_a.shape[0] != prev_a.shape[0] or new_a.shape[1:-1] != prev_a.shape[1:-1]:
        raise ValueError(
            f"{who}: previous audio {_shape(prev_a)} and new audio {_shape(new_a)} "
            "differ in batch or channels."
        )

    try:
        new_frames = frames_of(new_v.shape[2])
        prev_frames = frames_of(prev_v.shape[2])
    except ValueError as exc:
        raise ValueError(f"{who}: {exc}") from exc

    if not is_legal_frames(new_frames) or not is_legal_frames(prev_frames):
        raise ValueError(f"{who}: frame counts must be 17n+5, got new {new_frames} and previous {prev_frames}.")
    if new_frames < plan["frames"] or prev_frames < plan["frames"]:
        raise ValueError(
            f"{who}: both clips must be at least {plan['frames']} frames, got new {new_frames} and previous {prev_frames}."
        )

    before = prev_frames - plan["frames"]
    src = 5 * (before // 17)
    if src + held > prev_v.shape[2] or held > new_v.shape[2]:
        raise ValueError(
            f"{who}: not enough video latents to hold {plan['held_frames']} frames "
            f"(previous {_shape(prev_v)}, new {_shape(new_v)})."
        )

    video = new_v.clone()
    video[:, :, :held] = prev_v[:, :, src:src + held].to(device=video.device, dtype=video.dtype)

    video_mask = torch.ones_like(video)
    for i in range(held):
        video_mask[:, :, i] = held_weight(i, held)

    a_dst = plan["audio_steps"]
    a_src = audio_steps(before)
    if a_dst > new_a.shape[-1] or a_src + a_dst > prev_a.shape[-1]:
        raise ValueError(
            f"{who}: audio is shorter than the {plan['frames']}-frame overlap "
            f"(previous {_shape(prev_a)}, new {_shape(new_a)}, need {a_dst} steps from index {a_src})."
        )

    audio = new_a.clone()
    audio[..., :a_dst] = prev_a[..., a_src:a_src + a_dst].to(device=audio.device, dtype=audio.dtype)
    audio_mask = torch.ones_like(audio)
    audio_mask[..., :a_dst] = 0.0

    return video, audio, video_mask, audio_mask, {
        "src_latent": src,
        "held": held,
        "held_frames": plan["held_frames"],
        "free_frames": plan["free_frames"],
        "overlap": plan["frames"],
        "audio_steps": a_dst,
        "audio_src": a_src,
        "prev_frames": prev_frames,
        "new_frames": new_frames,
    }


def step_ratio(sigma, sigmas):
    """next sigma / current sigma, clamped to 0..1. The last step is 0."""
    sg = sigmas.detach().float().flatten().cpu()
    now = float(torch.as_tensor(sigma).detach().float().flatten()[0])
    if now <= 0 or sg.numel() == 0:
        return 0.0
    index = int(torch.argmin((sg - now).abs()))
    nxt = float(sg[index + 1]) if index + 1 < sg.numel() else 0.0
    return max(0.0, min(1.0, nxt / now))


def scale_held(video_mask, ratio, held=HELD_LATENTS):
    """Multiply the held video latents by this step's noise ratio. A 0 at the join stays 0."""
    out = video_mask.clone()
    end = min(held, out.shape[2])
    if end > 0 and ratio != 1.0:
        out[:, :, :end] = out[:, :, :end] * ratio
    return out


def scale_denoise_mask(mask, ratio, shapes=None, held=HELD_LATENTS):
    """Apply scale_held to the video stream of a nested or packed sampler mask."""
    if shapes is not None and len(shapes) > 1:
        import comfy.utils
        parts = [p.clone() for p in comfy.utils.unpack_latents(mask, shapes)]
        _scale_parts(parts, ratio, held)
        packed, _ = comfy.utils.pack_latents(parts)
        return packed

    if getattr(mask, "is_nested", False) and not torch.is_tensor(mask):
        from comfy.nested_tensor import NestedTensor
        parts = [p.clone() for p in mask.unbind()]
        _scale_parts(parts, ratio, held)
        return NestedTensor(tuple(parts))

    return scale_held(mask, ratio, held)


def _scale_parts(parts, ratio, held):
    video = max(parts, key=lambda p: p.ndim)
    scaled = scale_held(video, ratio, held)
    for i, part in enumerate(parts):
        if part is video:
            parts[i] = scaled
            return


def save_av(path, video, audio):
    import safetensors.torch
    safetensors.torch.save_file(
        {
            VIDEO_KEY: video.detach().cpu().contiguous(),
            AUDIO_KEY: audio.detach().cpu().contiguous(),
        },
        path,
        metadata={"format": "cherry_h3_av"},
    )


def strip_safetensors(path):
    """Selected save path with the .safetensors suffix removed."""
    suffix = ".safetensors"
    if isinstance(path, str) and path.lower().endswith(suffix):
        return path[: -len(suffix)]
    return path


def load_av(path, who="Cherry Load H3 Latent"):
    import safetensors.torch
    try:
        tensors = safetensors.torch.load_file(path)
    except Exception as exc:
        raise ValueError(f"{who}: could not read {path} ({exc}).") from exc
    if VIDEO_KEY not in tensors or AUDIO_KEY not in tensors:
        raise ValueError(f"{who}: {path} has keys {sorted(tensors)}, expected {VIDEO_KEY} and {AUDIO_KEY}.")
    return tensors[VIDEO_KEY], tensors[AUDIO_KEY]


def latent_from_av(video, audio):
    from comfy.nested_tensor import NestedTensor
    return {"samples": NestedTensor((video, audio))}


def trim_span(mode, total, overlap=DEFAULT_OVERLAP):
    """Frames to drop off the front and the back. The latent is never trimmed."""
    plan = overlap_plan(overlap)
    lock = plan["held_frames"]
    free = plan["free_frames"]
    if mode == "first clip":
        head, tail = 0, free
    elif mode == "middle":
        head, tail = lock, free
    elif mode == "last clip":
        head, tail = lock, 0
    else:
        raise ValueError(f"Cherry Trim Extend: mode must be first clip, middle, or last clip, got {mode!r}.")
    total = int(total)
    keep = total - head - tail
    if keep <= 0:
        raise ValueError(
            f"Cherry Trim Extend: cutting {head} off the front and {tail} off the end "
            f"leaves nothing of a {total}-frame clip."
        )
    return head, tail


def trim_media(images, audio, mode, overlap=DEFAULT_OVERLAP):
    head, tail = trim_span(mode, images.shape[0], overlap)
    end = images.shape[0] - tail
    out_images = images[head:end]
    if audio is None:
        return out_images, None, head, tail

    waveform = audio["waveform"]
    rate = int(audio["sample_rate"])
    cut = int(round(head / float(FPS) * rate))
    want = int(round((images.shape[0] - head - tail) / float(FPS) * rate))
    length = int(waveform.shape[-1])
    if cut >= length and want > 0:
        raise ValueError(f"Cherry Trim Extend: cutting {head} frames of sound leaves nothing. Check the audio.")
    waveform = waveform[..., cut:cut + want]
    have = int(waveform.shape[-1])
    if have < want:
        waveform = torch.nn.functional.pad(waveform, (0, want - have))
    return out_images, {"waveform": waveform, "sample_rate": rate}, head, tail
