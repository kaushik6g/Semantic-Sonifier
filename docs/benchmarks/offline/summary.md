# Text analysis benchmark

Strategy | Cases | Median ms | P95 ms | Error rate | Fallback rate
---|---:|---:|---:|---:|---:
legacy | 30 | 0.925 | 1.081 | 0.00% | 0.00%

Pending strategies: zero, few, context, rag, refined

## Means and sample counts

{
  "legacy": {
    "n": 30,
    "median_ms": 0.9252999998352607,
    "p95_ms": 1.0812000000441913,
    "metrics": {
      "error": {
        "mean": 0,
        "n": 30
      },
      "fallback": {
        "mean": 0,
        "n": 30
      },
      "latency_ms": {
        "mean": 0.9244199999860333,
        "n": 30
      },
      "prompt_caption_coverage": {
        "mean": 1.0,
        "n": 30
      },
      "temperature": {
        "mean": 0.3,
        "n": 30
      }
    }
  }
}