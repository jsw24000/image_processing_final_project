from contextlib import contextmanager
from pathlib import Path


@contextmanager
def use_local_weights(classes, repo_id: str, snapshot: Path):
    """Redirect the pinned upstream's loaders without editing its source.

    The official constructor hardcodes a Hub ID. The pinned diffusers version
    still calls model_info for sharded Hub IDs in offline mode. An actual local
    directory bypasses that Hub-only path. This context changes only the path
    and local_files_only; it keeps the original model classes and weights.
    """
    missing = object()
    previous = []
    try:
        for model_class in classes:
            descriptor = model_class.__dict__.get("from_pretrained", missing)
            original = model_class.from_pretrained

            def load(path, *args, _original=original, **kwargs):
                if str(path) == repo_id:
                    path = str(snapshot)
                    kwargs["local_files_only"] = True
                return _original(path, *args, **kwargs)

            previous.append((model_class, descriptor))
            model_class.from_pretrained = staticmethod(load)
        yield
    finally:
        for model_class, descriptor in reversed(previous):
            if descriptor is missing:
                delattr(model_class, "from_pretrained")
            else:
                model_class.from_pretrained = descriptor
