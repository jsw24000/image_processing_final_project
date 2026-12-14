from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class GenerationRequest:
    image_path: Path
    output_dir: Path
    seed: int = 42
    prompt: str = ""
    trajectory: str = "landscape"
    # Trusted maintenance queue only; never accepted by the HTTP upload route.
    resume_from_job_id: str | None = None
    mode: Literal["single_image", "multiview"] = "single_image"
    image_paths: tuple[Path, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "image_path", Path(self.image_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "image_paths", tuple(Path(path) for path in self.image_paths))
        if self.mode not in {"single_image", "multiview"}:
            raise ValueError("Unsupported generation mode")
        if self.mode == "multiview" and (not 2 <= len(self.image_paths) <= 16
                or len(set(self.image_paths)) != len(self.image_paths)
                or self.image_paths[0] != self.image_path or self.resume_from_job_id is not None):
            raise ValueError("Multiview requests require a reference image and distinct observations")


class WorldGenerator(ABC):
    @property
    def is_loaded(self) -> bool:
        return False

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def generate(self, request: GenerationRequest, stage: Callable[[str], None]) -> dict: ...

    @abstractmethod
    def export(self, scene, output_dir: Path, **kwargs) -> dict: ...

    @abstractmethod
    def unload(self) -> None: ...
