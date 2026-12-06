# Third-party source management

Run `bash scripts/fetch_upstream.sh` to create an ignored **clean** FlashWorld
checkout at the pinned revision in `configs/model-lock.json`.
This repository does not vendor the upstream source, weights or license files.
The fetched checkout retains its original LICENSE and Git history.

No submodule is used; a fresh clone needs the fetch/setup script. Model imports
occur only inside the dedicated worker process. Local compatibility behavior
lives in the adapter and the standard PLY exporter, not an edited upstream tree.
See `docs/THIRD_PARTY.md` for provenance and the distinct weight license.
