# Architecture

The original entry points remain demo.py, start_api.py and start_web.py. The import namespace is src. In a checkout, src/__init__.py extends the search path to include the root packages. setup.py maps those same packages into src in a wheel. The new packages live directly under src.

```mermaid
flowchart LR
  U[Streamlit] --> API[FastAPI]
  API -->|image| V[Shared ImageAnalyzer]
  V --> B[BLIP-2 caption]
  V --> C[CLIP top moods]
  B --> F[Visual evidence]
  C --> F
  F --> L[Legacy rules]
  L -->|original process route| M[MusicGen]
  API -->|interpret JSON| D[Scene director]
  F --> D
  S[Session preferences and summaries] --> D
  D --> P[Bounded planner]
  P --> T[Typed local tools]
  T --> R[FAISS knowledge index]
  R --> X[Budgeted context]
  T --> X
  D --> X
  X --> G[Gemini or Ollama]
  G --> J[Validate Scene]
  J --> E[Independent checks]
  E -->|bounded revision| X
  E --> O[Best scene and metrics]
  J -->|repair exhausted| L
```

## Execution

Image requests use a locked, process-local SemanticSonifier. The v2 route runs only its ImageAnalyzer and original rule formatter. Text requests can run without PyTorch imports. FastAPI schedules blocking v2 analysis outside the event loop, with four concurrent worker slots and a per-stage deadline. Timing out a Python thread cannot stop an active native inference. The slot stays occupied until it finishes. Use a single worker on constrained hardware.

Result plus local request data carry the current stage, evidence, tools, scores and attempts. A small bounded loop keeps the control flow visible. A model may choose a read-only tool or finish. When tool planning fails, deterministic context assembly still runs. Each selected tool is removed from the next menu. A structured generation follows. Validation gets one repair if budget remains. Low-scoring results can be revised twice by default.

## Data boundaries

Gemini requires an explicit external-context switch and key. Caption, mood scores, preferences, instructions, enabled summaries, references and selected tool outputs can be transmitted. These fields can contain personal information. Review them before enabling external processing. Images and audio buffers are never sent to either LLM. Ollama accepts loopback URLs only. Use a local model and control model downloads separately.

A bearer key scopes the in-memory session. Up to 512 entries retain four short summaries each, with a default 30-minute TTL checked on reads. Restarting the process clears sessions. Avoid shared keys. Multiple workers need a shared store or sticky routing. The API is designed for a trusted local environment. Add authentication, origin controls, TLS, request-body limits at ingress, rate limits and artifact retention before exposing it to a network. The original launcher binds all interfaces.

Analysis logging uses the existing logger hierarchy. JSON_LOGS emits a JSON event in the existing formatted log message. Request IDs, times, model configuration, stage, counts, scores and sanitized tool events are logged. The underlying legacy CLI and model wrappers have separate logging behavior. Keep legacy logs private.

## Hardware

BLIP-2, CLIP and MusicGen are third-party pretrained models. DeviceManager selects CUDA, MPS or CPU. The legacy BLIP wrapper requests float16 even on CPU, where operation support and memory vary. The example CPU YAML is not applied automatically. The embedding service uses CPU and caches one model. Initial model downloads require access to the configured registry or pre-populated caches. No GPU is needed for the text API, mocks or local FAISS search.
