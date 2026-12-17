"""Train & build the ONNX CLIP ViT-B/32 vector index for India's Top 50 travel destinations."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session
from tokenizers import Tokenizer

from config import BASE_DIR
from database.models import Destination

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
INDEX_FILE = BASE_DIR / "database" / "india_top50_clip_index.npz"

_CLIP_SESSIONS: dict[str, object] = {}


def _resolve_local_clip_dir() -> Path | None:
    """Locate the cached Xenova/clip-vit-base-patch32 ONNX snapshot directory."""
    pattern = os.path.expanduser("~/.cache/huggingface/hub/models--Xenova--clip-vit-base-patch32/snapshots/*")
    matches = sorted(glob.glob(pattern))
    for path_str in matches:
        snap = Path(path_str)
        if (
            (snap / "onnx" / "vision_model_quantized.onnx").exists()
            and (snap / "onnx" / "text_model_quantized.onnx").exists()
            and (snap / "tokenizer.json").exists()
        ):
            return snap
    return None


def get_onnx_clip_sessions() -> dict[str, object] | None:
    """Load and cache local ONNX CLIP vision, text, and tokenizer sessions."""
    if _CLIP_SESSIONS:
        return _CLIP_SESSIONS
    clip_dir = _resolve_local_clip_dir()
    if clip_dir is None:
        return None

    vis = ort.InferenceSession(
        str(clip_dir / "onnx" / "vision_model_quantized.onnx"),
        providers=["CPUExecutionProvider"],
    )
    txt = ort.InferenceSession(
        str(clip_dir / "onnx" / "text_model_quantized.onnx"),
        providers=["CPUExecutionProvider"],
    )
    tok = Tokenizer.from_file(str(clip_dir / "tokenizer.json"))
    _CLIP_SESSIONS.update({"vision": vis, "text": txt, "tokenizer": tok})
    return _CLIP_SESSIONS


def preprocess_clip_image(image_path: Path) -> np.ndarray:
    """Resize, center-crop to 224x224, and normalize RGB tensor for CLIP ViT-B/32."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        scale = 224.0 / min(w, h)
        new_w, new_h = max(224, int(round(w * scale))), max(224, int(round(h * scale)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = (new_w - 224) // 2
        top = (new_h - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - CLIP_MEAN) / CLIP_STD
    chw = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw, dtype=np.float32)


def encode_image_clip(image_path: Path) -> np.ndarray | None:
    """Return L2-normalized 512-dim CLIP image embedding via ONNX Runtime."""
    sessions = get_onnx_clip_sessions()
    if not sessions:
        return None
    vis = sessions["vision"]
    pixel_values = preprocess_clip_image(image_path)
    embeds = vis.run(["image_embeds"], {"pixel_values": pixel_values})[0][0]
    norm = np.linalg.norm(embeds)
    return (embeds / norm).astype(np.float32) if norm > 0 else embeds.astype(np.float32)


def encode_texts_clip(prompts: list[str]) -> np.ndarray | None:
    """Return L2-normalized 512-dim CLIP text embeddings for a list of prompts."""
    sessions = get_onnx_clip_sessions()
    if not sessions or not prompts:
        return None
    txt = sessions["text"]
    tok = sessions["tokenizer"]

    pad_id = 49407
    seq_len = 77
    batch_ids = np.full((len(prompts), seq_len), pad_id, dtype=np.int64)
    for row_idx, prompt in enumerate(prompts):
        ids = tok.encode(prompt).ids[:seq_len]
        batch_ids[row_idx, : len(ids)] = ids

    embeds = txt.run(["text_embeds"], {"input_ids": batch_ids})[0]
    norms = np.linalg.norm(embeds, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (embeds / norms).astype(np.float32)


def build_india_top50_index(db: Session, output_path: Path = INDEX_FILE) -> Path | None:
    """Precompute and save multi-prompt CLIP embeddings for all seeded Indian destinations."""
    destinations = list(db.scalars(select(Destination).order_by(Destination.id)).all())
    if not destinations or get_onnx_clip_sessions() is None:
        return None

    dest_ids = []
    vectors = []

    for dest in destinations:
        prompts = [
            f"a travel photograph of {dest.name} in {dest.state}, India",
            f"famous Indian {dest.category} landmark: {dest.name}, {dest.description[:120]}",
            f"tourist destination photo at {dest.name} {dest.state} India {dest.category}",
        ]
        text_vecs = encode_texts_clip(prompts)
        if text_vecs is None:
            return None
        fused = text_vecs.mean(axis=0)

        # Blend lightly with reference thumbnail embedding if local image exists
        if dest.image_url.startswith("/static/"):
            ref_path = BASE_DIR / dest.image_url.lstrip("/")
            if ref_path.exists():
                img_vec = encode_image_clip(ref_path)
                if img_vec is not None:
                    fused = 0.85 * fused + 0.15 * img_vec

        norm = np.linalg.norm(fused)
        if norm > 0:
            fused = fused / norm
        dest_ids.append(dest.id)
        vectors.append(fused.astype(np.float32))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        destination_ids=np.array(dest_ids, dtype=np.int32),
        embeddings=np.vstack(vectors),
    )
    return output_path


if __name__ == "__main__":
    from database.db_connection import get_db_session, init_db

    init_db()
    with get_db_session() as session:
        path = build_india_top50_index(session)
        if path:
            data = np.load(path)
            print(f"Trained ONNX CLIP index saved to {path} | shape={data['embeddings'].shape}")
        else:
            print("Failed to build ONNX CLIP index.")