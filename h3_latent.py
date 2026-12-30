"""MiniMax H3 frame grid and the one extend join.

A legal clip is 17n+5 pixel frames, which is 5n+2 video latents. The first
latent of every 17-frame cycle stands for 1 pixel frame and the next four
stand for 4 each. 39 frames is the shortest legal length that is also an
exact 40 Hz audio length (a multiple of 3 frames at 24 fps).
"""

import math

import torch

FPS = 24
OVERLAP_FRAMES = 39
LOCK_FRAMES = 22
FREE_FRAMES = 17
HELD_LATENTS = 7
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


def extend_latents(new_samples, previous_samples, who="Cherry Extend Latent"):
    """Paste the previous tail onto the new latent and build the noise masks.

    Returns video, audio, video_mask, audio_mask, and a small info dict. The video
    mask is the softness ramp on the 7 held latents and 1 everywhere else. The
    audio mask is 0 for the whole 39-frame overlap.
    """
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
    if new_frames < OVERLAP_FRAMES or prev_frames < OVERLAP_FRAMES:
        raise ValueError(
            f"{who}: both clips must be at least {OVERLAP_FRAMES} frames, got new {new_frames} and previous {prev_frames}."
        )

    before = prev_frames - OVERLAP_FRAMES
    src = 5 * (before // 17)
    if src + HELD_LATENTS > prev_v.shape[2] or HELD_LATENTS > new_v.shape[2]:
        raise ValueError(
            f"{who}: not enough video latents to hold {LOCK_FRAMES} frames "
            f"(previous {_shape(prev_v)}, new {_shape(new_v)})."
        )

    video = new_v.clone()
    video[:, :, :HELD_LATENTS] = prev_v[:, :, src:src + HELD_LATENTS].to(device=video.device, dtype=video.dtype)

    video_mask = torch.ones_like(video)
    for i in range(HELD_LATENTS):
        video_mask[:, :, i] = held_weight(i)

    a_dst = audio_steps(OVERLAP_FRAMES)
    a_src = audio_steps(before)
    if a_dst > new_a.shape[-1] or a_src + a_dst > prev_a.shape[-1]:
        raise ValueError(
            f"{who}: audio is shorter than the {OVERLAP_FRAMES}-frame overlap "
            f"(previous {_shape(prev_a)}, new {_shape(new_a)}, need {a_dst} steps from index {a_src})."
        )

    audio = new_a.clone()
    audio[..., :a_dst] = prev_a[..., a_src:a_src + a_dst].to(device=audio.device, dtype=audio.dtype)
    audio_mask = torch.ones_like(audio)
    audio_mask[..., :a_dst] = 0.0

    return video, audio, video_mask, audio_mask, {
        "src_latent": src,
        "held": HELD_LATENTS,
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


def scale_denoise_mask(mask, ratio, shapes=None):
    """Apply scale_held to the video stream of a nested or packed sampler mask."""
    if shapes is not None and len(shapes) > 1:
        import comfy.utils
        parts = [p.clone() for p in comfy.utils.unpack_latents(mask, shapes)]
        _scale_parts(parts, ratio)
        packed, _ = comfy.utils.pack_latents(parts)
        return packed

    if getattr(mask, "is_nested", False) and not torch.is_tensor(mask):
        from comfy.nested_tensor import NestedTensor
        parts = [p.clone() for p in mask.unbind()]
        _scale_parts(parts, ratio)
        return NestedTensor(tuple(parts))

    return scale_held(mask, ratio)


def _scale_parts(parts, ratio):
    video = max(parts, key=lambda p: p.ndim)
    scaled = scale_held(video, ratio)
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


def trim_span(mode, total):
    """Frames to drop off the front and the back. The latent is never trimmed."""
    if mode == "first clip":
        head, tail = 0, FREE_FRAMES
    elif mode == "middle":
        head, tail = LOCK_FRAMES, FREE_FRAMES
    elif mode == "last clip":
        head, tail = LOCK_FRAMES, 0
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


def trim_media(images, audio, mode):
    head, tail = trim_span(mode, images.shape[0])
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
