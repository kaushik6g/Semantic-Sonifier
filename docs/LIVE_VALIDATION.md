# Live model validation

A hosted T4 runtime ran public checkpoints against scikit-learn's sample flower photograph. The image, model weights and runtime files were confined to the virtual machine for the hosted run. The project archive contains the source and text results only. No personal image, Google Drive mount, private credential or original audio generation was needed.

## Observations

- **CLIP** returned joyful (0.235), serene (0.184) and light (0.125) on the hosted image request. These are relative scores over the configured tags.
- **BLIP-2** captioned the image as “two orange dahlias in a garden with green leaves.” The separate short-caption probe initially returned the legacy fallback because a 24-token total cap was below the 33-token prompt length. The updated wrapper switches to a new-token limit only when the input consumes the total budget. The opt-in test rejects the fallback. The strict T4 rerun passed after accounting for implicit visual tokens when the processor returned only pixel values.
- **MiniLM and FAISS** returned the expected topics for three probes about rain at night, piano and reverberation. These targeted checks do not establish general precision or recall.
- **MusicGen-small** produced finite logits from the pretrained conditional model and a single decoder start token. This test did not synthesize or play audio, verify the WAV endpoint with real generation or measure listener quality.
- **Ollama and Qwen3 1.7B** returned a validated scene. The hosted FastAPI request returned HTTP 200 in intelligent mode and classified the garden as serene. No reference passed the configured retrieval threshold for this image. An invalid model-selected tool call was rejected, and deterministic context assembly continued.
- **Streamlit** was exercised with a live FastAPI server, Qwen3 0.6B, a supplied caption and measured CLIP scores before switching to cloud execution. Comparison tabs, a follow-up and session clearing worked. No claims are made about the visual quality of the UI.
- **Cleanup** removed the locally downloaded checkpoints, incomplete downloads, index and temporary Ollama binaries. The local benchmark was stopped at the user's request. Only the complete hosted run should be used for comparisons.

## Hosted benchmark

Each run reused 30 synthetic captions and mood scores across six strategies. The [aggregate CSV](benchmarks/cloud/summary.csv) transcribes the saved Colab summaries for both runs. Tool counts by strategy come from the reported means and group sizes. Individual cloud rows were not recovered from the browser export. Latencies exclude image inference and audio.

| Revised strategy | Median ms | P95 ms | Mean heuristic score | Calls succeeded / attempted |
|---|---:|---:|---:|---:|
| Legacy rules | 0.30 | 0.71 | N/A | No calls |
| Zero-shot | 1700.91 | 1907.68 | 0.7322 | 2/2 |
| Few-shot | 1693.36 | 1848.08 | 0.7025 | 4/4 |
| Context | 1673.02 | 1827.69 | 0.7138 | 7/7 |
| Retrieval | 1847.00 | 2076.58 | 0.6887 | 30/30 |
| Retrieval with refinement | 4534.59 | 5245.74 | 0.6923 | 30/30 |

In the initial run, the planner supplied extra arguments to a no-argument tool. Strict validation rejected all 148 attempted calls. The Ollama planner now omits redundant tools for facts already available in context and asks for relevant calls only. The revised run recorded 73 successful calls out of 73 attempts, zero error flags and zero fallbacks. All 150 LLM outputs passed first-pass schema validation in each run. Tool execution success alone cannot establish selection accuracy. In a separate live choice test, Qwen chose retrieval for a reverberation query and returned the Acoustics reference. The revised image API check also passed.

Zero-shot scored highest on this small synthetic set. Both retrieval strategies averaged 0.4 sources per case. Refinement averaged 1.67 iterations and the mean change from its own initial score was 0.0000. The difference between separate retrieval and refined runs cannot be attributed to refinement. Keep refinement optional given the added latency and lack of measured benefit.

## Reproduction

Use the supplied GPU notebook in a fresh hosted Colab GPU runtime. The embedded source is a snapshot, so changes made later in the checkout will not automatically propagate. The notebook runs Python subprocesses for separate checks, then creates /content/sonifier-report.zip. The setup installs Transformers 4.57.6. Colab warned about unrelated preinstalled packages requiring a newer huggingface-hub and PEFT's future Transformers compatibility. Use a disposable runtime and avoid reusing it for unrelated notebooks.

The tests/live_models.py module is opt-in. It accepts SONIFIER_MODEL_DIR containing the four checkpoint directories, SONIFIER_TEST_IMAGE and SONIFIER_TEST_DEVICE. The LLM tests additionally require an Ollama endpoint, explicit LLM enablement and a model supporting typed functions. See the notebook for exact settings.

No independent human annotations were available. Mood agreement, word overlap and validation rates are engineering signals. They cannot demonstrate emotional correctness. Gemini was not exercised live.
