"""ComfyUI custom node: LoadFaceEmbedding.

Reads face_archive exported embeddings/identity_<id>.npy (float32, shape (512,),
L2-normalized) and outputs a torch tensor for Arc2Face Generator.

Install: copy this folder into ComfyUI/custom_nodes/face_archive_loader/.
NOTE: EMBEDDING_TYPE must match the `face_embedding` input type of your installed
ComfyUI-Arc2Face Generator node. If connections are rejected, inspect that node's
INPUT_TYPES and set EMBEDDING_TYPE accordingly (one-line change).
"""

from __future__ import annotations

import os

import numpy as np
import torch

# Тип должен совпадать с входным типом face_embedding у Arc2Face Generator.
# Если нода не соединяется — посмотрите INPUT_TYPES генератора и поправьте константу.
EMBEDDING_TYPE = "FACE_EMBEDDING"


class LoadFaceEmbedding:
    """Load a 512-d ArcFace ID vector from .npy and feed Arc2Face."""

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 (ComfyUI API)
        return {
            "required": {
                "path": ("STRING", {"default": "embeddings/identity_1.npy", "multiline": False}),
            },
            "optional": {
                "normalize": ("BOOLEAN", {"default": True}),
                "add_batch_dim": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = (EMBEDDING_TYPE,)
    RETURN_NAMES = ("face_embedding",)
    FUNCTION = "load"
    CATEGORY = "face_archive"

    def load(self, path: str, normalize: bool = True, add_batch_dim: bool = False):
        """Validate, normalize, convert to torch.float32 (512,) [or (1,512)]."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Embedding file not found: {path}")
        vec = np.load(path, allow_pickle=False)
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        if vec.shape[0] != 512:
            raise ValueError(f"Expected 512 features, got {vec.shape[0]} in {path}")
        if normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
        tensor = torch.from_numpy(vec.astype(np.float32))
        if add_batch_dim:
            tensor = tensor.unsqueeze(0)
        return (tensor,)

    @classmethod
    def IS_CHANGED(cls, path: str, **kwargs):  # noqa: N802
        """Invalidate cache when file changes."""
        try:
            return os.path.getmtime(path)
        except OSError:
            return float("nan")


NODE_CLASS_MAPPINGS = {"LoadFaceEmbedding": LoadFaceEmbedding}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadFaceEmbedding": "Load Face Embedding (face_archive)"}