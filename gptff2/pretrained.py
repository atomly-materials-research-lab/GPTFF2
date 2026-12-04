from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Final

DEFAULT_MODEL_NAME: Final = "GPTFF2-MatPES_PBE_2025.2"
DEFAULT_MODEL_FILENAME: Final = f"{DEFAULT_MODEL_NAME}.pt"
DEFAULT_MODEL_RESOURCE_PACKAGE: Final = "gptff2.assets"
DEFAULT_MODEL_RESOURCE_PARTS: Final = ("MatPES-PBE-2025.2", DEFAULT_MODEL_FILENAME)
DEFAULT_MODEL_SHA256: Final = "6188c7caf935e174e9723b5cbc490166cb7935d4404d034307df257464c74db4"


@dataclass(frozen=True)
class PretrainedModelSpec:
    name: str
    filename: str
    resource_package: str
    resource_parts: tuple[str, ...]
    sha256: str

    @property
    def resource(self):
        return files(self.resource_package).joinpath(*self.resource_parts)


PRETRAINED_MODELS: Final[Mapping[str, PretrainedModelSpec]] = {
    DEFAULT_MODEL_NAME: PretrainedModelSpec(
        name=DEFAULT_MODEL_NAME,
        filename=DEFAULT_MODEL_FILENAME,
        resource_package=DEFAULT_MODEL_RESOURCE_PACKAGE,
        resource_parts=DEFAULT_MODEL_RESOURCE_PARTS,
        sha256=DEFAULT_MODEL_SHA256,
    ),
    "GPTFF2-Metal-Energy": PretrainedModelSpec(
        name="GPTFF2-Metal-Energy",
        filename="GPTFF2-Metal-Energy.pt",
        resource_package=DEFAULT_MODEL_RESOURCE_PACKAGE,
        resource_parts=("GPTFF2-Metal", "GPTFF2-Metal-Energy.pt"),
        sha256="c7ebca408288f18f24f0ff9bdc24e0ef73eb9df0da860aad500a1f4499f9343d",
    ),
    "GPTFF2-Metal-Force": PretrainedModelSpec(
        name="GPTFF2-Metal-Force",
        filename="GPTFF2-Metal-Force.pt",
        resource_package=DEFAULT_MODEL_RESOURCE_PACKAGE,
        resource_parts=("GPTFF2-Metal", "GPTFF2-Metal-Force.pt"),
        sha256="2c17fefee7d149f5862fbaab15bda6fc0eca5d599640833708fed8903f6fc64e",
    ),
}


def available_models() -> tuple[str, ...]:
    return tuple(PRETRAINED_MODELS)


def get_model_spec(model_name: str | None = None) -> PretrainedModelSpec:
    name = model_name or DEFAULT_MODEL_NAME
    try:
        return PRETRAINED_MODELS[name]
    except KeyError as exc:
        available = ", ".join(available_models())
        raise ValueError(f"Unknown GPTFF2 pretrained model {name!r}. Available models: {available}.") from exc


def resolve_model_path(model_path: str | Path) -> Path:
    """Resolve an explicit checkpoint path."""

    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"GPTFF2 checkpoint not found: {path}")
    return path


def _load_checkpoint_file(model_path: Path) -> dict[str, Any]:
    import torch

    return torch.load(
        model_path,
        map_location=torch.device("cpu"),
        weights_only=True,
    )


def _load_packaged_checkpoint(
    model_name: str | None = None,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    import torch

    spec = get_model_spec(model_name)
    with as_file(spec.resource) as path:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Packaged GPTFF2 checkpoint is missing: {path}")
        if verify and path_checksum(path) != spec.sha256:
            raise ValueError(
                f"Checksum mismatch for pretrained model {spec.name!r}. "
                f"Expected {spec.sha256}."
            )
        return torch.load(
            path,
            map_location=torch.device("cpu"),
            weights_only=True,
        )


def model_checksum(model_name: str | None = None) -> str:
    spec = get_model_spec(model_name)
    with spec.resource.open("rb") as file:
        return _hash_stream(file)


def path_checksum(path: str | Path) -> str:
    with open(resolve_model_path(path), "rb") as file:
        return _hash_stream(file)


def _hash_stream(file) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()
