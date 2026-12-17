"""Built-in ComfyUI image/video workflow presets and API graph compilers."""

from __future__ import annotations

import copy
from typing import Any

from ..schemas import (
    CreateMediaJobRequest,
    GpuTier,
    MediaKind,
    MediaWorkflowPreset,
)

WORKFLOW_PRESETS: list[MediaWorkflowPreset] = [
    MediaWorkflowPreset(
        id="flux-schnell-t2i",
        name="FLUX.1-schnell (Text → Image · Fast)",
        kind=MediaKind.IMAGE,
        mode="t2i",
        model_slug="flux1-schnell-fp8",
        recommended_gpu=GpuTier.L4,
        description="Starter preset: crisp 4-step FLUX.1-schnell FP8 image generation on L4/A100/G4.",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
    ),
    MediaWorkflowPreset(
        id="flux-dev-t2i",
        name="FLUX.1-dev (Text → Image · High Quality)",
        kind=MediaKind.IMAGE,
        mode="t2i",
        model_slug="flux1-dev-fp8",
        recommended_gpu=GpuTier.L4,
        description="20-step FLUX.1-dev FP8 generation for higher prompt adherence and detail.",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 20, "cfg": 1.0},
    ),
    MediaWorkflowPreset(
        id="flux-dev-i2i",
        name="FLUX.1-dev (Image → Image)",
        kind=MediaKind.IMAGE,
        mode="i2i",
        model_slug="flux1-dev-fp8",
        recommended_gpu=GpuTier.L4,
        description="Transform or restyle an uploaded image with adjustable denoise strength.",
        requires_image=True,
        defaults={"width": 1024, "height": 1024, "steps": 20, "cfg": 1.0, "denoise": 0.65},
    ),
    MediaWorkflowPreset(
        id="krea2-turbo-t2i",
        name="Krea-2 Turbo (Text → Image · 8 steps · ZH/EN)",
        kind=MediaKind.IMAGE,
        mode="t2i",
        model_slug="krea2-turbo-fp8",
        recommended_gpu=GpuTier.L4,
        description="Fast 8-step Krea-2 Turbo FP8 with Qwen3-VL 4B (understands Chinese & English prompts natively).",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    ),
    MediaWorkflowPreset(
        id="krea2-raw-t2i",
        name="Krea-2 Raw (Text → Image · Best for LoRAs · ZH/EN)",
        kind=MediaKind.IMAGE,
        mode="t2i",
        model_slug="krea2-raw-fp8",
        recommended_gpu=GpuTier.L4,
        description="Base Krea-2 Raw FP8 checkpoint (Chinese & English) compatible with Krea-2-Raw LoRAs.",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 24, "cfg": 3.5},
    ),
    MediaWorkflowPreset(
        id="qwen-image-2.1-t2i",
        name="Qwen-Image-2.1 (Text → Image · 2K · ZH/EN)",
        kind=MediaKind.IMAGE,
        mode="t2i",
        model_slug="qwen-image-2.1-int8",
        recommended_gpu=GpuTier.L4,
        description="Native Qwen-Image-2.1 INT8 ConvRot with Qwen3-VL 8B (Chinese & English prompts, up to 2K) on L4/A100/G4.",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 40, "cfg": 1.0},
    ),
    MediaWorkflowPreset(
        id="qwen-image-2.1-edit",
        name="Qwen-Image-2.1 (Instruction Image Edit · ZH/EN)",
        kind=MediaKind.IMAGE,
        mode="i2i",
        model_slug="qwen-image-2.1-int8",
        recommended_gpu=GpuTier.L4,
        description="Instruction-based image editing (reference <image1>, full denoise=1.0) using QwenImage21Cache.",
        requires_image=True,
        defaults={"width": 1024, "height": 1024, "steps": 40, "cfg": 1.0, "denoise": 1.0},
    ),
    MediaWorkflowPreset(
        id="qwen-image-2.1-rgba",
        name="Qwen-Image-2.1 (Transparent RGBA PNG · ZH/EN)",
        kind=MediaKind.IMAGE,
        mode="t2i",
        model_slug="qwen-image-2.1-int8",
        recommended_gpu=GpuTier.L4,
        description="Generate isolated subjects with a native alpha channel and transparent PNG background.",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 40, "cfg": 1.0},
    ),
    MediaWorkflowPreset(
        id="ltx-video-t2v",
        name="LTX-Video 2B (Text → Video · Fast)",
        kind=MediaKind.VIDEO,
        mode="t2v",
        model_slug="ltx-video-2b",
        recommended_gpu=GpuTier.L4,
        description="Fast 2B latent video generation (~768x512, 49 frames) on T4 or L4.",
        requires_image=False,
        defaults={"width": 768, "height": 512, "steps": 20, "cfg": 3.0, "frames": 49, "fps": 24},
    ),
    MediaWorkflowPreset(
        id="ltx-video-i2v",
        name="LTX-Video 2B (Image → Video)",
        kind=MediaKind.VIDEO,
        mode="i2v",
        model_slug="ltx-video-2b",
        recommended_gpu=GpuTier.L4,
        description="Animate a start frame into a smooth video clip using LTX-Video 2B.",
        requires_image=True,
        defaults={"width": 768, "height": 512, "steps": 20, "cfg": 3.0, "frames": 49, "fps": 24},
    ),
    MediaWorkflowPreset(
        id="wan21-t2v-1.3b",
        name="Wan 2.1 1.3B (Text → Video)",
        kind=MediaKind.VIDEO,
        mode="t2v",
        model_slug="wan21-t2v-1.3b",
        recommended_gpu=GpuTier.L4,
        description="Lightweight Wan 2.1 1.3B text-to-video synthesis with UMT5-XXL + Wan VAE.",
        requires_image=False,
        defaults={"width": 832, "height": 480, "steps": 25, "cfg": 6.0, "frames": 49, "fps": 16},
    ),
    MediaWorkflowPreset(
        id="wan21-i2v-14b-fp8",
        name="Wan 2.1 14B FP8 (Image → Video · High Quality)",
        kind=MediaKind.VIDEO,
        mode="i2v",
        model_slug="wan21-i2v-14b-fp8",
        recommended_gpu=GpuTier.L4,
        description="High-fidelity Wan 2.1 14B FP8 image-to-video with CLIP Vision conditioning.",
        requires_image=True,
        defaults={"width": 832, "height": 480, "steps": 20, "cfg": 5.0, "frames": 49, "fps": 16},
    ),
    MediaWorkflowPreset(
        id="custom-comfyui",
        name="Custom ComfyUI API Workflow (JSON)",
        kind=MediaKind.IMAGE,
        mode="custom",
        model_slug="flux1-schnell-fp8",
        recommended_gpu=GpuTier.L4,
        description="Run any exported ComfyUI API-format JSON workflow with optional prompt/seed injection.",
        requires_image=False,
        defaults={"width": 1024, "height": 1024, "steps": 20, "cfg": 1.0},
    ),
]

_PRESET_MAP: dict[str, MediaWorkflowPreset] = {p.id: p for p in WORKFLOW_PRESETS}


def list_workflow_presets() -> list[MediaWorkflowPreset]:
    """Return built-in workflow presets with FLUX.1-schnell first."""
    return list(WORKFLOW_PRESETS)


def get_workflow_preset(workflow_id: str) -> MediaWorkflowPreset | None:
    """Look up a workflow preset by ID."""
    return _PRESET_MAP.get(workflow_id)


def _flux_checkpoint_name(model_slug: str) -> str:
    if "dev" in model_slug:
        return "flux1-dev-fp8.safetensors"
    return "flux1-schnell-fp8.safetensors"


def _apply_lora(
    graph: dict[str, Any],
    model_ref: list[Any],
    lora_name: str | None,
    strength: float,
) -> list[Any]:
    """Splice a `LoraLoaderModelOnly` node when `lora_name` is provided."""
    if not lora_name:
        return model_ref
    graph["50"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {
            "model": model_ref,
            "lora_name": lora_name,
            "strength_model": strength,
        },
    }
    return ["50", 0]


def compile_comfyui_prompt(
    preset: MediaWorkflowPreset,
    req: CreateMediaJobRequest,
    *,
    seed: int,
    uploaded_image_name: str | None = None,
    lora_name: str | None = None,
) -> dict[str, Any]:
    """Compile a MediaWorkflowPreset + request parameters into a ComfyUI `/prompt` API graph."""
    model_slug = req.model_slug or preset.model_slug

    if preset.mode == "custom":
        if not req.custom_workflow_json or not isinstance(req.custom_workflow_json, dict):
            raise ValueError("Custom workflow requires a valid ComfyUI API JSON object.")
        graph = copy.deepcopy(req.custom_workflow_json)
        prompt_text = req.prompt.strip()
        injected_prompt = False
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue
            cls_type = str(node.get("class_type") or "")
            if cls_type == "KSampler" and "seed" in inputs:
                inputs["seed"] = seed
            elif cls_type == "LoadImage" and uploaded_image_name:
                inputs["image"] = uploaded_image_name
            elif cls_type == "CLIPTextEncode" and prompt_text and not injected_prompt:
                inputs["text"] = prompt_text
                injected_prompt = True
            elif cls_type == "TextEncodeQwenImage21" and prompt_text and not injected_prompt:
                inputs["prompt"] = prompt_text
                injected_prompt = True
            elif cls_type in ("LoraLoaderModelOnly", "LoraLoader") and lora_name:
                inputs["lora_name"] = lora_name
                inputs["strength_model"] = req.lora_strength
        return graph

    if preset.id in ("krea2-turbo-t2i", "krea2-raw-t2i"):
        unet_name = (
            "krea2_raw_fp8_scaled.safetensors"
            if preset.id == "krea2-raw-t2i" or "raw" in model_slug
            else "krea2_turbo_fp8_scaled.safetensors"
        )
        graph = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_4b_fp8_scaled.safetensors",
                    "type": "krea2",
                    "device": "default",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "qwen_image_vae.safetensors"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.prompt, "clip": ["2", 0]},
            },
            "6": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": req.width, "height": req.height, "batch_size": 1},
            },
        }
        if req.negative_prompt.strip():
            graph["5"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.negative_prompt, "clip": ["2", 0]},
            }
        else:
            graph["5"] = {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["4", 0]},
            }
        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)
        graph["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
        graph["9"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": "colabby_krea2"},
        }
        return graph

    if preset.id in ("qwen-image-2.1-t2i", "qwen-image-2.1-edit", "qwen-image-2.1-rgba"):
        is_edit = preset.id == "qwen-image-2.1-edit"
        is_rgba = preset.id == "qwen-image-2.1-rgba"
        if is_edit and not uploaded_image_name:
            raise ValueError("Qwen-Image-2.1 Edit workflow requires an uploaded input image.")

        prompt_text = req.prompt.strip()
        if is_rgba and prompt_text:
            low_prompt = prompt_text.lower()
            if not any(tok in low_prompt for tok in ("rgba", "transparent", "alpha", "透明")):
                prompt_text = (
                    f"This is an RGBA image with transparency. {prompt_text}. "
                    "The image has an alpha channel and a transparent background."
                )

        # Qwen-Image-2.1 requires dimensions divisible by 32.
        qwen_w = max(256, (req.width // 32) * 32)
        qwen_h = max(256, (req.height // 32) * 32)

        graph = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "qwen_image_2.1_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_8b_int8_convrot.safetensors",
                    "type": "qwen_image",
                    "device": "default",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"},
            },
        }
        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)

        if is_edit:
            edit_res = max(256, min(2048, max(qwen_w, qwen_h)))
            graph["9"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            graph["11"] = {
                "class_type": "QwenImage21Cache",
                "inputs": {"model": model_ref, "device": "auto", "dtype": "default"},
            }
            graph["4"] = {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {
                    "clip": ["2", 0],
                    "prompt": prompt_text,
                    "negative_prompt": req.negative_prompt or "",
                    "resolution": edit_res,
                    "vae": ["3", 0],
                    "images.image_1": ["9", 0],
                },
            }
            sampler_model_ref: list[Any] = ["11", 0]
            latent_ref: list[Any] = ["4", 2]
            prefix = "colabby_qwen21_edit"
        else:
            graph["4"] = {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {
                    "clip": ["2", 0],
                    "prompt": prompt_text,
                    "negative_prompt": req.negative_prompt or "",
                    "resolution": 1024,
                },
            }
            graph["5"] = {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": qwen_w, "height": qwen_h, "batch_size": 1},
            }
            sampler_model_ref = model_ref
            latent_ref = ["5", 0]
            prefix = "colabby_qwen21_rgba" if is_rgba else "colabby_qwen21_t2i"

        graph["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": sampler_model_ref,
                "positive": ["4", 0],
                "negative": ["4", 1],
                "latent_image": latent_ref,
                "seed": seed,
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["7"] = {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}}
        graph["8"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["7", 0], "filename_prefix": prefix},
        }
        return graph

    if preset.id in ("flux-schnell-t2i", "flux-dev-t2i"):
        ckpt = _flux_checkpoint_name(model_slug)
        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.prompt, "clip": ["1", 1]},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.negative_prompt or "", "clip": ["1", 1]},
            },
            "4": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": req.width, "height": req.height, "batch_size": 1},
            },
        }
        pos_ref: list[Any] = ["2", 0]
        if preset.id == "flux-dev-t2i":
            graph["12"] = {
                "class_type": "FluxGuidance",
                "inputs": {"conditioning": ["2", 0], "guidance": 3.5},
            }
            pos_ref = ["12", 0]
        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)
        graph["5"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": pos_ref,
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": seed,
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
        graph["9"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": "colabby"},
        }
        return graph

    if preset.id == "flux-dev-i2i":
        if not uploaded_image_name:
            raise ValueError("Image-to-Image workflow requires an uploaded input image.")
        ckpt = _flux_checkpoint_name(model_slug)
        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.prompt, "clip": ["1", 1]},
            },
            "12": {
                "class_type": "FluxGuidance",
                "inputs": {"conditioning": ["2", 0], "guidance": 3.5},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.negative_prompt or "", "clip": ["1", 1]},
            },
            "4": {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}},
            "5": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["4", 0], "vae": ["1", 2]},
            },
        }
        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)
        graph["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["12", 0],
                "negative": ["3", 0],
                "latent_image": ["5", 0],
                "seed": seed,
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": req.denoise,
            },
        }
        graph["7"] = {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}}
        graph["9"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["7", 0], "filename_prefix": "colabby"},
        }
        return graph

    if preset.id in ("ltx-video-t2v", "ltx-video-i2v"):
        eff_frames = min(req.frames, 17) if req.preview_mode else req.frames
        eff_steps = min(req.steps, 12) if req.preview_mode else req.steps
        graph = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "ltx-video-2b-v0.9.5.safetensors"},
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": "t5xxl_fp8_e4m3fn_scaled.safetensors", "type": "ltxv"},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": req.prompt, "clip": ["2", 0]},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": req.negative_prompt or "low quality, blurry, jittery, artifacts",
                    "clip": ["2", 0],
                },
            },
            "5": {
                "class_type": "LTXVConditioning",
                "inputs": {
                    "positive": ["3", 0],
                    "negative": ["4", 0],
                    "frame_rate": float(req.fps),
                },
            },
        }
        if preset.mode == "i2v":
            if not uploaded_image_name:
                raise ValueError("LTX Image-to-Video workflow requires an uploaded start image.")
            graph["6"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            graph["7"] = {
                "class_type": "LTXVImgToVideo",
                "inputs": {
                    "positive": ["5", 0],
                    "negative": ["5", 1],
                    "vae": ["1", 2],
                    "image": ["6", 0],
                    "width": req.width,
                    "height": req.height,
                    "length": eff_frames,
                    "batch_size": 1,
                    "strength": 1.0,
                },
            }
            pos_ref, neg_ref, lat_ref = ["7", 0], ["7", 1], ["7", 2]
        else:
            graph["7"] = {
                "class_type": "EmptyLTXVLatentVideo",
                "inputs": {
                    "width": req.width,
                    "height": req.height,
                    "length": eff_frames,
                    "batch_size": 1,
                },
            }
            pos_ref, neg_ref, lat_ref = ["5", 0], ["5", 1], ["7", 0]

        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)
        graph["8"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": lat_ref,
                "seed": seed,
                "steps": eff_steps,
                "cfg": req.cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}}
        graph["99"] = {
            "class_type": "SaveWEBM",
            "inputs": {
                "images": ["10", 0],
                "filename_prefix": "colabby_ltx",
                "codec": "vp9",
                "fps": float(req.fps),
                "crf": 24.0,
            },
        }
        return graph

    if preset.id == "wan21-t2v-1.3b":
        eff_frames = min(req.frames, 17) if req.preview_mode else req.frames
        eff_steps = min(req.steps, 12) if req.preview_mode else req.steps
        graph = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "wan2.1_t2v_1.3B_fp16.safetensors",
                    "weight_dtype": "default",
                },
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"},
            },
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": req.prompt, "clip": ["2", 0]}},
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": req.negative_prompt or "static, blurry, distorted, low quality",
                    "clip": ["2", 0],
                },
            },
            "6": {
                "class_type": "EmptyHunyuanLatentVideo",
                "inputs": {
                    "width": req.width,
                    "height": req.height,
                    "length": eff_frames,
                    "batch_size": 1,
                },
            },
        }
        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)
        graph["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": eff_steps,
                "cfg": req.cfg,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
        graph["99"] = {
            "class_type": "SaveWEBM",
            "inputs": {
                "images": ["8", 0],
                "filename_prefix": "colabby_wan",
                "codec": "vp9",
                "fps": float(req.fps),
                "crf": 24.0,
            },
        }
        return graph

    if preset.id == "wan21-i2v-14b-fp8":
        if not uploaded_image_name:
            raise ValueError("Wan 2.1 Image-to-Video workflow requires an uploaded start image.")
        eff_frames = min(req.frames, 17) if req.preview_mode else req.frames
        eff_steps = min(req.steps, 12) if req.preview_mode else req.steps
        graph = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "wan2.1_i2v_480p_14B_fp8_e4m3fn.safetensors",
                    "weight_dtype": "fp8_e4m3fn",
                },
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"},
            },
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
            "4": {
                "class_type": "CLIPVisionLoader",
                "inputs": {"clip_name": "clip_vision_h.safetensors"},
            },
            "5": {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}},
            "6": {
                "class_type": "CLIPVisionEncode",
                "inputs": {"clip_vision": ["4", 0], "image": ["5", 0], "crop": "center"},
            },
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": req.prompt, "clip": ["2", 0]}},
            "8": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": req.negative_prompt or "static, blurry, distorted, low quality",
                    "clip": ["2", 0],
                },
            },
            "9": {
                "class_type": "WanImageToVideo",
                "inputs": {
                    "positive": ["7", 0],
                    "negative": ["8", 0],
                    "vae": ["3", 0],
                    "clip_vision_output": ["6", 0],
                    "start_image": ["5", 0],
                    "width": req.width,
                    "height": req.height,
                    "length": eff_frames,
                    "batch_size": 1,
                },
            },
        }
        model_ref = _apply_lora(graph, ["1", 0], lora_name, req.lora_strength)
        graph["10"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["9", 2],
                "seed": seed,
                "steps": eff_steps,
                "cfg": req.cfg,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["11"] = {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}}
        graph["99"] = {
            "class_type": "SaveWEBM",
            "inputs": {
                "images": ["11", 0],
                "filename_prefix": "colabby_wan_i2v",
                "codec": "vp9",
                "fps": float(req.fps),
                "crf": 24.0,
            },
        }
        return graph

    raise ValueError(f"Unsupported workflow preset: {preset.id}")
