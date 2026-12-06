from backend.services.world_generation.base import GenerationRequest, WorldGenerator


class ImageTo3DPipeline:
    """Stage 2 entry point. Stage 1 can compose this without changing its API."""

    def __init__(self, world_generator: WorldGenerator):
        self.world_generator = world_generator

    def run(self, request: GenerationRequest, stage):
        return self.world_generator.generate(request, stage)
