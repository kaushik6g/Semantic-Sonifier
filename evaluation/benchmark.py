"""Reproducible, text-only comparisons on pre-extracted visual signals."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from src.agents.orchestrator import interpret
from src.llm.schemas import Request, Scene
from src.llm.settings import Settings

from .metrics import coverage

STRATEGIES = {
    "legacy": None,
    "zero": "baseline_v1",
    "few": "few_shot_v1",
    "context": "structured_v1",
    "rag": "rag_v1",
    "refined": "rag_v1",
}


def score(case, strategy, c, rules=None):
    req = Request.model_validate(case["request"])
    req.mode = "legacy" if strategy == "legacy" else "intelligent"
    req.provider = c.llm_provider
    req.rag = strategy in ("rag", "refined")
    cfg = c.model_copy(
        update={
            "prompt_version": STRATEGIES[strategy] or "baseline_v1",
            "rag_enabled": req.rag and c.rag_enabled,
            "refinement_enabled": strategy == "refined",
            "evaluation_enabled": True,
        }
    )
    start = perf_counter()
    r = interpret(req, cfg)
    if strategy == "legacy" and rules:
        r.rule_prompt = rules(
            req.caption,
            r.primary_mood,
            dict(sorted(req.mood_scores.items(), key=lambda kv: -kv[1])),
        )
    elapsed = (perf_counter() - start) * 1000
    m = r.metrics
    labels = case.get("labels") or {}
    scene = r.scene
    row = {
        "id": case["id"],
        "kind": case["kind"],
        "strategy": strategy,
        "version": STRATEGIES[strategy],
        "model": m["model"] if strategy != "legacy" else None,
        "provider": m["provider"] if strategy != "legacy" else None,
        "temperature": c.llm_temperature,
        "latency_ms": elapsed,
        "fallback": int(m["fallback"]),
        "error": int("error" in m or bool(r.warnings)),
        "warnings": " | ".join(r.warnings),
    }
    if r.rule_prompt:
        row["prompt_caption_coverage"] = coverage(req.caption, r.rule_prompt)
    if strategy != "legacy":
        row.update(
            schema_valid=int(scene is not None),
            first_valid=int(scene is not None and not m["validation_failures"]),
            llm_ms=m["llm_ms"],
            input_tokens=m.get("input_tokens"),
            output_tokens=m.get("output_tokens"),
            estimated_cost=None,
        )
    if (
        strategy != "legacy"
        and m["provider"] == "gemini"
        and c.pricing_model
        and c.pricing_model == m["model"]
        and c.price_input_per_million is not None
        and c.price_output_per_million is not None
        and "input_tokens" in m
        and "output_tokens" in m
    ):
        row["estimated_cost"] = (
            m["input_tokens"] * c.price_input_per_million
            + m["output_tokens"] * c.price_output_per_million
        ) / 1_000_000
    if strategy != "legacy":
        row.update(
            steps=m["steps"],
            validation_failures=m["validation_failures"],
            retries=m["retries"],
            tool_count=len(r.tools),
            tool_names=",".join(t["name"] for t in r.tools),
            refinement_count=len(r.refinements),
            retrieval_ms=m["retrieval_ms"],
        )
    if scene:
        row.update(r.evaluation)
        row.pop("feedback", None)
        row["completeness"] = len(scene.model_fields_set) / len(Scene.model_fields)
        if strategy == "refined":
            row["improvement"] = r.evaluation["score"] - m["initial_score"]
    if labels.get("mood") and (scene or strategy == "legacy"):
        row["mood_accuracy"] = int(
            (scene.primary_emotion if scene else r.primary_mood).casefold()
            == labels["mood"].casefold()
        )
    if labels.get("reference") and (scene or strategy == "legacy"):
        row["reference_coverage"] = coverage(
            labels["reference"], scene.scene_summary if scene else r.caption
        )
    if req.rag:
        row["retrieved"] = len(r.sources)
    if req.rag and labels.get("relevant_ids"):
        relevant = set(labels["relevant_ids"])
        hits = len(relevant & {d.id for d in r.sources[: cfg.rag_top_k]})
        row.update(
            precision_at_k=hits / cfg.rag_top_k, recall_at_k=hits / len(relevant)
        )
    if strategy != "legacy" and "tools" in labels and cfg.agent_enabled:
        row["tool_accuracy"] = int([t["name"] for t in r.tools] == labels["tools"])
    if r.tools:
        row["tool_success"] = mean(int(t["success"]) for t in r.tools)
    return row


def summarize(rows):
    result = {}
    for key in STRATEGIES:
        group = [r for r in rows if r["strategy"] == key]
        if not group:
            continue
        times = sorted(r["latency_ms"] for r in group)
        metrics = {}
        for field in sorted(set().union(*group)):
            values = [r[field] for r in group if isinstance(r.get(field), (float, int))]
            if values:
                metrics[field] = {"mean": mean(values), "n": len(values)}
        result[key] = {
            "n": len(group),
            "median_ms": median(times),
            "p95_ms": times[ceil(0.95 * len(times)) - 1],
            "metrics": metrics,
        }
    return result


def benchmark(cases, c, out, live=False, rules=None):
    if live and not (c.llm_enabled and c.rag_enabled):
        raise ValueError("Enable LLM and RAG before the six-way comparison")
    rows = [
        score(case, k, c, rules)
        for case in cases
        for k in STRATEGIES
        if k == "legacy" or live
    ]
    if not rows:
        raise ValueError("Empty dataset")
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    config = c.model_dump(exclude={"gemini_api_key", "ollama_base_url"})
    if Path(c.embedding_model).is_absolute():
        config["embedding_model"] = Path(c.embedding_model).name
    (out / "results.json").write_text(
        json.dumps({"config": config, "rows": rows, "summary": summary}, indent=2),
        encoding="utf8",
    )
    with (out / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Text analysis benchmark",
        "",
        "Strategy | Cases | Median ms | P95 ms | Error rate | Fallback rate",
        "---|---:|---:|---:|---:|---:",
    ]
    for key, s in summary.items():
        report.append(
            f"{key} | {s['n']} | {s['median_ms']:.3f} | {s['p95_ms']:.3f} | {s['metrics']['error']['mean']:.2%} | {s['metrics']['fallback']['mean']:.2%}"
        )
    report += [
        "",
        "Pending strategies: "
        + (", ".join(k for k in STRATEGIES if k not in summary) or "none"),
        "",
        "## Means and sample counts",
        "",
        json.dumps(summary, indent=2),
    ]
    (out / "summary.md").write_text("\n".join(report), encoding="utf8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).parent / "datasets/synthetic.json",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    from src.models.sonifier import MusicOrchestrator

    benchmark(
        json.loads(args.dataset.read_text(encoding="utf8")),
        Settings.load(),
        args.out,
        args.live,
        MusicOrchestrator()._create_intelligent_prompt,
    )
