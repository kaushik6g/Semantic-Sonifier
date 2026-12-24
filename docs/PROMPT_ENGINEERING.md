# Scene prompting

The model has two roles in separate requests. The planner selects functions. The director returns the scene contract. This separation lets models that cannot combine tool use and structured output still supply a scene.

| Version | Purpose |
| --- | --- |
| baseline_v1 | Zero-shot caption baseline with the same output contract |
| few_shot_v1 | Eight short cue-to-emotion examples demonstrate how to justify a label |
| structured_v1 | Compare top visual labels with the caption, light, motion and preferences |
| rag_v1 | Ground interpretation in local passages while excluding new visual claims |
| refinement_v1 | Review explicit feedback and the prior scene while preserving supported details |

Set PROMPT_VERSION to choose a starting template. The structured default switches to rag_v1 when passages are available. A follow-up with a previous scene selects refinement_v1. Metrics expose the selected versions.

## Context and validation

The system role and schema remain separate from JSON evidence. User requests can change emphasis within the task. Evidence has descending priority from request to image, preferences, knowledge, feedback, previous result, tool outputs and recent summaries. Exact duplicate sources are removed. A UTF-8 byte count divided by three estimates tokens including the system message. Lower-priority arrays and strings lose their tails first. Oversize objects are omitted. Missing image evidence causes fallback. This estimate excludes provider framing and native tool declarations.

Pydantic validates required fields, exact types, finite scores, text lengths and extra keys. Each SDK receives the JSON schema. During Ollama tool planning, the application omits functions that simply echo the input caption, scores and preferences. The model can still select comparison, retrieval and request-specific capabilities. Unknown tools and extra arguments are rejected. Malformed results receive at most one correction using a bounded fragment of invalid output. Unavailable providers or exhausted repairs return the original caption and moods with a warning. The user sees a short evidence explanation. No private reasoning field is requested. The application removes repeated emotion labels and preference claims that do not match supplied preference values. The filtered_labels count records these removals. Free-form claims in the scene text still require review.

Prompt instructions alone cannot guarantee injection resistance. Tool names are checked against a per-request registry, arguments and outputs have explicit schemas, and all functions operate on bounded evidence. No tool accepts paths, URLs, programs or shell commands. Audio analysis is available only to Python callers passing an authorized normalized mono float array and sample rate through interpret(..., audio=(samples, rate)). Only duration, RMS, peak and rate are returned.

## Retrieval and feedback

Markdown headings group paragraphs into topical chunks. Keep paragraphs at most 500 characters and headings short. Content and model hashes index a local NumPy matrix of normalized vectors. Unchanged chunks retain embeddings. FAISS recreates a flat inner-product index from the matrix, then filters nearest neighbors by threshold. Delete the cache to force rebuilding after replacing model weights under the same name. See [evaluation](EVALUATION.md) for precision and recall.

Independent checks identify missing caption terms, unsupported elements, a small list of opposite attributes, mood disagreement and preference omissions. Structured feedback names weak dimensions. Only a strictly higher score replaces the current result. MAX_AGENT_STEPS limits model rounds including repairs and revisions. Transport retries have a separate ceiling. No result is treated as a verified emotional judgment.
