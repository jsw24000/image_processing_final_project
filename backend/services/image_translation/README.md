# Image translation service

The team's handoff v1.1 is integrated here. processing.py retains the wavelet/edge
reference algorithm; provider.py handles external image edits; service.py validates
images and controls concurrency, timeout and safe failures. No CUDA model here.

`/api/preprocess` validates and returns original JPEG/PNG bytes unchanged.
`/api/realistic` uses CPU references and the configured external provider to return
RGB PNG. The frontend then submits it through the existing Image-to-3D endpoint.

No automatic paid retries or runtime imports from the ignored handoff folder.
Direct `/api/generate` remains independent. See
[integration documentation](../../../docs/IMAGE_SERVICES.md) for configuration,
the frontend contract and the distinction between mock and real tests.
