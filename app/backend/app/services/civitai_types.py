"""Map the intended use of an individual published file, not just its listing."""
from pathlib import PureWindowsPath
from typing import Literal

from app.services.model_library import MODEL_TYPE_EXTENSIONS

Kind = Literal["Checkpoint", "LORA", "TextualInversion", "VAE", "Detection", "Controlnet", "Upscaler"]
CATEGORIES = {"Checkpoint":"checkpoint", "LORA":"lora", "TextualInversion":"embedding",
              "VAE":"vae", "Detection":"detailer", "Controlnet":"controlnet", "Upscaler":"upscaler"}
DIRECTORIES = {"Checkpoint":"checkpoints", "LORA":"loras", "TextualInversion":"embeddings",
               "VAE":"vae", "Detection":"adetailer", "Controlnet":"controlnet", "Upscaler":"upscalers"}


def accepts_file(kind, parent, file):
    role = file.get("type")
    if kind == "VAE" and role == "VAE":
        return True
    if kind == "Detection" and parent == "Other":
        return role in {"Other","Model","Archive"} and PureWindowsPath(file.get("name") or "").suffix.lower() in (MODEL_TYPE_EXTENSIONS["detailer"] | {".zip"})
    return parent == kind and (role == "Model" or kind == "TextualInversion" and role == "Negative"
                               or kind == "Detection" and role in {"Other","Archive"})
