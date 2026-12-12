from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenerationRequest:
    image_path: Path
    output_dir: Path
    seed: int = 42
    prompt: str = ""
    trajectory: str = "landscape"
    # Trusted maintenance queue only; never accepted by the HTTP upload route.
    resume_from_job_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "image_path", Path(self.image_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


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
