# Future Stage 1 boundary

Current inputs are already photorealistic JPEG/PNG images. No translation model,
external translation request, fake result or painting detector is implemented.

**Independent service:** the caller obtains a real image from Stage 1, then uploads
it to the existing `POST /api/generate` contract.

**Integrated service:** add an `ImageTranslationService` with
`translate(input_path, output_dir, options) -> translated_image_path`, then add a
separate painting-to-world pipeline that composes that service with
`ImageTo3DPipeline`. Preserve `/api/generate` as the direct Image-to-3D route.
Keep Stage 1 model lifecycle, credentials and provenance outside the world adapter.
