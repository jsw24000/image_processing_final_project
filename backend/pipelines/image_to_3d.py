from backend.services.world_generation.base import GenerationRequest, WorldGenerator


class ImageTo3DPipeline:
    """Stage 2 entry point. Stage 1 can compose this without changing its API."""

    def __init__(self, world_generator: WorldGenerator):
        self.world_generator = world_generator

    # Forward the generation request and stage callback to the adapter; return its asset/result dictionary.
    def run(self, request: GenerationRequest, stage):
        return self.world_generator.generate(request, stage)
