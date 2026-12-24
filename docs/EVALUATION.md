# Evaluation protocol

Run from the checkout with the legacy model libraries and analysis dependencies installed.

```bash
python -m src.evaluation.benchmark --out outputs/offline
python -m src.evaluation.benchmark --live --dataset evaluation/datasets/synthetic.json --out outputs/live
```

The default command runs only the original rule formatter and top-mood selection. It loads no weights. The second command requires explicit LLM and RAG enablement, an available model and an embedding cache or download access. It can incur charges. Each of the 30 synthetic inputs is evaluated by the original rules, zero-shot, few-shot, structured context, RAG and RAG with refinement. This comparison starts from precomputed caption and scores. It excludes vision inference and audio synthesis.

Each run writes results.json, results.csv and summary.md. Use a fresh output path per run. Preserve the model identifier, exact local model revision, dependency versions, machine type, temperature, flags, source documents and dataset with each run. Compare runs on the same hardware. Latency includes context, tool selection, transport, retries, evaluation and revisions. P95 uses nearest rank.

## Data

The included captions and alternating mood scores are synthetic fixtures. No human labels are supplied. For a scored study, collect 30–50 independent annotations or more. Have blinded raters label each example independently, resolve disagreements in a separate adjudication pass and keep held-out cases away from prompt tuning. Use an array with id, kind, request and labels. Set kind to human for independently labeled items. The request uses the [API schema](API.md). Optional label fields are mood, reference, relevant_ids (chunk IDs) and tools (ordered expected function names). Leave unknown labels absent. Use evaluation/datasets/ratings.csv for blinded 1–5 human ratings, from poor to excellent. Keep identifiers pseudonymous.

## Reading the results

- Schema validity measures a usable final object. first_valid additionally requires no validation failures. Completeness measures the fraction of explicit required fields on valid scenes.
- Relevance is caption term recall in the summary, environment and elements. Consistency measures how many proposed element terms appear in the caption. Contradiction checks use a small opposite-word list. Lexical metrics miss synonyms and negation.
- Mood agreement compares against the top input score. Mood accuracy requires a human label. Reference coverage requires independently written reference text. Preference adherence averages requested term coverage and one minus absolute energy error where available.
- Retrieval precision divides unique relevant hits by K. Recall divides hits by the number of labeled relevant passages. Tool accuracy requires exact ordered matches. Execution success is the fraction of successful calls per run.
- The refinement score averages available heuristic signals. Improvement is final minus initial score. Error rate includes warnings and degraded runs. Fallback is the fraction of intelligent requests that returned legacy evidence. Inspect counts before comparing conditional means.
- SDK token counts may be absent. Cost remains empty unless verified prices are configured with PRICING_MODEL, PRICE_INPUT_PER_MILLION and PRICE_OUTPUT_PER_MILLION for the selected Gemini model. This simple estimate excludes unreported usage and tiered pricing.

See [hosted validation](LIVE_VALIDATION.md) for live benchmark results. An independently rated human study remains pending. A high overlap score alone cannot establish audio quality or emotional correctness. CLAP evaluation is outside this implementation.
