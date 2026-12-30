"""Cherry H3 save, load, extend, and trim."""

import os

import folder_paths
from comfy_api.latest import io

from .h3_latent import (
    DEFAULT_OVERLAP,
    OVERLAP_CHOICES,
    _as_pair,
    extend_latents,
    latent_from_av,
    load_av,
    save_av,
    scale_denoise_mask,
    step_ratio,
    strip_safetensors,
    trim_media,
)

OVERLAP_OPTIONS = [str(n) for n in OVERLAP_CHOICES]

SAVE_NAME = "Cherry Save H3 Latent"
LOAD_NAME = "Cherry Load H3 Latent"
EXTEND_NAME = "Cherry Extend Latent"
TRIM_NAME = "Cherry Trim Extend"
NONE_SAVED = "(none saved yet)"
SUBFOLDER = "cherry_h3"


def _output_dir():
    return folder_paths.get_output_directory()


def _saved_files():
    root = os.path.join(_output_dir(), SUBFOLDER)
    found = []
    if not os.path.isdir(root):
        return found
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if name.endswith(".safetensors"):
                full = os.path.join(dirpath, name)
                found.append(os.path.relpath(full, _output_dir()).replace("\\", "/"))
    found.sort()
    return found


def _resolve_output(rel, who):
    root = os.path.realpath(_output_dir())
    path = os.path.realpath(os.path.join(root, rel))
    if path != root and not path.startswith(root + os.sep):
        raise ValueError(f"{who}: {rel} is outside the output folder.")
    if not os.path.isfile(path):
        raise ValueError(f"{who}: no file {rel} in the output folder.")
    return path


def _shapes_of(model):
    obj = model
    for _ in range(6):
        if obj is None:
            return None
        shapes = getattr(obj, "latent_shapes", None)
        if shapes:
            return shapes
        obj = getattr(obj, "inner_model", None)
    return None


def _with_step_scale(model, held):
    """Each sampling step multiplies the held video mask by next_sigma / current_sigma."""
    patched = model.clone()
    previous = patched.model_options.get("denoise_mask_function")

    def fn(sigma, mask, extra_options):
        if previous is not None:
            mask = previous(sigma, mask, extra_options)
        sigmas = extra_options.get("sigmas")
        if sigmas is None:
            return mask
        ratio = step_ratio(sigma, sigmas)
        return scale_denoise_mask(mask, ratio, _shapes_of(extra_options.get("model")), held)

    patched.model_options["denoise_mask_function"] = fn
    return patched


class CherrySaveH3Latent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CherrySaveH3Latent",
            display_name=SAVE_NAME,
            category="cherry/h3",
            description="Write an H3 video+audio latent to the output folder. The built-in Save Latent cannot store this pair.",
            is_output_node=True,
            search_aliases=["save h3 latent", "cherry save latent"],
            inputs=[
                io.Latent.Input("latent", tooltip="The sampler's latent output. Video and audio are both saved."),
                io.String.Input("filename_prefix", default="cherry_h3/clip", tooltip="Saved under the ComfyUI output folder."),
            ],
            outputs=[io.Latent.Output(tooltip="The same latent, so decode can follow this node.")],
        )

    @classmethod
    def execute(cls, latent, filename_prefix) -> io.NodeOutput:
        video, audio = _as_pair(latent["samples"], SAVE_NAME)
        folder, name, counter, _sub, _prefix = folder_paths.get_save_image_path(
            filename_prefix or "cherry_h3/clip", _output_dir()
        )
        os.makedirs(folder, exist_ok=True)
        filename = f"{name}_{counter:05}_.safetensors"
        path = os.path.join(folder, filename)
        save_av(path, video, audio)
        print(f"[{SAVE_NAME}] {path}  video {tuple(video.shape)}  audio {tuple(audio.shape)}")
        return io.NodeOutput(latent)


class CherryLoadH3Latent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = _saved_files() or [NONE_SAVED]
        return io.Schema(
            node_id="CherryLoadH3Latent",
            display_name=LOAD_NAME,
            category="cherry/h3",
            description="Load a latent written by Cherry Save H3 Latent. Refresh the node list after a new save.",
            search_aliases=["load h3 latent", "cherry load latent"],
            inputs=[
                io.Combo.Input("latent", options=files, tooltip="Files in the output folder under cherry_h3/."),
            ],
            outputs=[
                io.Latent.Output(tooltip="Video+audio latent, with no noise mask."),
                io.String.Output(
                    "filename",
                    tooltip="The selected path with .safetensors removed. cherry_h3/clip_00001.safetensors becomes cherry_h3/clip_00001.",
                ),
            ],
        )

    @classmethod
    def execute(cls, latent) -> io.NodeOutput:
        if latent == NONE_SAVED:
            raise ValueError(f"{LOAD_NAME}: nothing saved yet. Run Cherry Save H3 Latent, then refresh this list.")
        name = strip_safetensors(latent)
        video, audio = load_av(_resolve_output(latent, LOAD_NAME), LOAD_NAME)
        video, audio = _as_pair(latent_from_av(video, audio)["samples"], LOAD_NAME)
        print(f"[{LOAD_NAME}] {latent}  video {tuple(video.shape)}  audio {tuple(audio.shape)}")
        return io.NodeOutput(latent_from_av(video, audio), name)


class CherryExtendLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CherryExtendLatent",
            display_name=EXTEND_NAME,
            category="cherry/h3",
            description=(
                "Continue a saved H3 clip. The overlap window lines up with the start of the new latent. "
                "22 frames of that window are copied when the window is that long, and the rest is left for the model. "
                "Put this between MiniMax H3 Reference to Video and the sampler. The prompt stays on the conditioning wire."
            ),
            search_aliases=["extend h3", "cherry extend", "seamless"],
            inputs=[
                io.Model.Input("model", tooltip="Passed through with the per-step context-noise scale."),
                io.Latent.Input("new_latent", tooltip="The empty latent from MiniMax H3 Reference to Video."),
                io.Latent.Input("previous_latent", tooltip="The loaded latent from the previous clip."),
                io.Combo.Input(
                    "overlap",
                    options=OVERLAP_OPTIONS,
                    default=str(DEFAULT_OVERLAP),
                    tooltip=(
                        "Frames of the previous tail that line up with the start of the new clip. "
                        "5 and 22 copy that whole tail and round the audio. "
                        "39 copies 22 and leaves 17 for the model, audio exact. "
                        "56 copies 22 and leaves 34 for the model, audio rounded. "
                        "Set Cherry Trim Extend to the same value."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(),
                io.Latent.Output(tooltip="New latent with the previous tail pasted in, plus the noise mask."),
            ],
        )

    @classmethod
    def execute(cls, model, new_latent, previous_latent, overlap) -> io.NodeOutput:
        video, audio, video_mask, audio_mask, info = extend_latents(
            new_latent["samples"], previous_latent["samples"], EXTEND_NAME, int(overlap)
        )
        out = {k: v for k, v in new_latent.items() if k not in ("samples", "noise_mask")}
        out["samples"] = latent_from_av(video, audio)["samples"]
        out["noise_mask"] = latent_from_av(video_mask, audio_mask)["samples"]
        print(
            f"[{EXTEND_NAME}] overlap {info['overlap']}: held latents 0..{info['held'] - 1} "
            f"<- previous latents {info['src_latent']}..{info['src_latent'] + info['held'] - 1} "
            f"({info['held_frames']} frames copied, {info['free_frames']} free, audio {info['audio_steps']} steps)"
        )
        return io.NodeOutput(_with_step_scale(model, info["held"]), out)


class CherryTrimExtend(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CherryTrimExtend",
            display_name=TRIM_NAME,
            category="cherry/h3",
            description=(
                "Cut the duplicated overlap after decode. Set overlap to the same value as Cherry Extend Latent. "
                "First clip drops the empty tail, last clip drops the copied start, middle drops both. "
                "Do not trim the saved latent."
            ),
            search_aliases=["trim h3", "cherry trim"],
            inputs=[
                io.Image.Input("images"),
                io.Combo.Input(
                    "mode",
                    options=["first clip", "middle", "last clip"],
                    default="last clip",
                    tooltip="first clip: drop the end. last clip: drop the copied start. middle: drop both.",
                ),
                io.Combo.Input(
                    "overlap",
                    options=OVERLAP_OPTIONS,
                    default=str(DEFAULT_OVERLAP),
                    tooltip=(
                        "Same value as Cherry Extend Latent. "
                        "5 cuts 5 off the front. 22 cuts 22 off the front. "
                        "39 cuts 22 off the front and 17 off the end. "
                        "56 cuts 22 off the front and 34 off the end."
                    ),
                ),
                io.Audio.Input("audio", optional=True),
            ],
            outputs=[
                io.Image.Output(),
                io.Audio.Output(),
            ],
        )

    @classmethod
    def execute(cls, images, mode, overlap, audio=None) -> io.NodeOutput:
        out_images, out_audio, head, tail = trim_media(images, audio, mode, int(overlap))
        print(f"[{TRIM_NAME}] {mode}: cut {head} off the front and {tail} off the end, kept {out_images.shape[0]} frames")
        return io.NodeOutput(out_images, out_audio)
