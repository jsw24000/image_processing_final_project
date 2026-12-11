"""Select the configured implementation without importing model code in the API."""


def create_generator(settings, model: str | None = None):
    selected = model or settings.world_generation_model
    if selected == "flashworld":
        from backend.services.world_generation.flashworld import FlashWorldAdapter

        return FlashWorldAdapter(settings)
    if selected == "lyra2_dmd":
        from backend.services.world_generation.lyra2 import Lyra2Adapter

        return Lyra2Adapter(settings)
    raise ValueError("Unsupported world generation model")
