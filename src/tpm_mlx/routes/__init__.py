# Copyright © 2026 TPM-MLX Authors. All rights reserved.

from tpm_mlx.routes.views import router as views_router
from tpm_mlx.routes.models import router as models_router
from tpm_mlx.routes.chat import router as chat_router
from tpm_mlx.routes.images import router as images_router
from tpm_mlx.routes.embeddings import router as embeddings_router
from tpm_mlx.routes.threed import router as threed_router
from tpm_mlx.routes.video import router as video_router
from tpm_mlx.routes.audio import router as audio_router

__all__ = [
    "views_router",
    "models_router",
    "chat_router",
    "images_router",
    "embeddings_router",
    "threed_router",
    "video_router",
    "audio_router",
]

