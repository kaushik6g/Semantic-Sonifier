# Implementation plan · 274bc3d

Clean main checkout, 52 tracked files including stale egg metadata and bytecode. The root contains models, utils, api, web, data/test_images and an empty evaluation package. setup.py searches a missing src directory. All eight probes in test_all_imports.py fail with missing src. Python 3.10.11 initially lacked pytest.

demo.py and FastAPI /process call SemanticSonifier.process_image. ImageAnalyzer lazily loads BLIP-2 and top-three CLIP tags. MusicOrchestrator combines caption, a secondary mood above 0.2 and keyword hints before MusicGenerator.process. Keep these public contracts, audio code and batch/context manager untouched. main.py is empty. Streamlit posts duration as form data while FastAPI expects a query parameter. start_web points at a missing path. YAML and rotating logs live in utils. DeviceManager selects CUDA, MPS or CPU but BLIP hardcodes half precision. Legacy image logs include captions.

1. Bridge src imports and packaging without moving files. Repair web startup and output directory creation. Isolate optional imports.
2. Add src/llm for schemas, SDK adapters, templates and budgeted context. Add local src/rag and src/agents for bounded planning, evaluation and best-result retention. Use process-local session storage and metadata-only telemetry.
3. Extend api/app.py with api/v2.py and web/app.py with a separate analysis panel. Reuse ImageAnalyzer. Keep legacy path keyless.
4. Extend evaluation with synthetic fixtures and opt-in benchmarks. Add tests, requirements groups, environment example, README and technical guides.

Validate with isolated pytest, CLI probes, SDK mocks, local vector tests and offline regressions. Old smoke scripts catch exceptions, write configuration and may download weights. Run in scratch with network model loading disabled. Keep Streamlit's NumPy/Pillow limits, FastAPI's AnyIO constraint and Transformers 4 compatibility in view. Require Python 3.10+ and Pydantic 2 for optional features. No live credentials or model downloads assumed.
