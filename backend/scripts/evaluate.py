"""Evaluate retrieval (always) and answers (opt-in).

    python -m scripts.evaluate                       # retrieval + gate calibration, no LLM, no network
    python -m scripts.evaluate --generate --delay 5  # also run the LLM (uses your free quota)

Writes JSON + a Markdown report to data/eval/ (git-ignored by default).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.evaluation import runner as R
from app.evaluation.dataset import load_questions, validate_labels
from app.rag.embeddings import get_embedder
from app.rag.retriever import Retriever
from app.rag.vector_store import FaissStore

THRESHOLDS = [round(0.05 * i, 2) for i in range(0, 15)]   # 0.00 .. 0.70
COVERAGES = [0.0, 0.15, 0.25, 0.35, 0.5]


def md_table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=s.data_dir / "eval" / "questions.jsonl")
    ap.add_argument("--out", type=Path, default=s.data_dir / "eval")
    ap.add_argument("--embedding-model", default=s.embedding_model)
    ap.add_argument("--generate", action="store_true", help="also evaluate answers with the configured LLM")
    ap.add_argument("--delay", type=float, default=5.0, help="seconds between LLM calls (free-tier rate limits)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions for --generate")
    args = ap.parse_args()

    embedder = get_embedder(args.embedding_model)
    store = FaissStore.load(s.data_dir / "index", expected_model=embedder.name)
    questions = load_questions(args.questions)
    labels = validate_labels(questions, store.chunks)
    if not labels.ok:
        print("LABEL PROBLEMS (fix before trusting any metric):")
        print("\n".join(" - " + p for p in labels.problems))
        return 2
    retriever = Retriever.from_settings(store, embedder, s)

    report: dict = {"embedding_model": embedder.name, "n_questions": len(questions),
                    "n_answerable": sum(q.answerable for q in questions),
                    "n_unanswerable": sum(not q.answerable for q in questions), "modes": {}}
    for mode in ("vector", "bm25", "hybrid"):
        report["modes"][mode] = R.ranking_metrics(R.probe(retriever, questions, mode=mode))
    for fusion in ("rrf", "weighted"):
        report["modes"][f"hybrid-{fusion}"] = R.ranking_metrics(R.probe(retriever, questions, mode="hybrid", fusion=fusion))

    probes = R.probe(retriever, questions, mode=s.retrieval_mode, fusion=s.fusion_method)
    rows = R.sweep(probes, THRESHOLDS, COVERAGES, use_vector=s.retrieval_mode != "bm25")
    reach = R.ceiling(probes)
    best = R.best_setting(rows, reach)
    cur = R.gate_metrics(probes, s.similarity_threshold, s.min_coverage, s.retrieval_mode != "bm25")
    report.update({"reachable_answer_rate": reach, "current_gate": cur, "best_gate": best, "gate_sweep": rows, "failures": R.failures(probes)})

    if args.generate:
        from app.evaluation.generation import run_generation, score_generation
        from app.providers.factory import build_llm
        from app.rag.generator import Generator
        gen = Generator(build_llm(s), s.max_output_tokens, s.max_context_tokens, s.max_history_messages)
        recs = asyncio.run(run_generation(gen, retriever, questions, args.delay, args.limit))
        report["generation"] = score_generation(recs, questions)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "answers.jsonl").write_text("\n".join(json.dumps(r.to_dict(), ensure_ascii=False) for r in recs), encoding="utf-8")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = ["mrr", "precision@1", "precision@3", "precision@5", "recall@1", "recall@3", "recall@5", "hit@1", "hit@5", "doc_hit@5"]
    md = [f"# Evaluation report\n\nEmbedding model: `{embedder.name}`. {report['n_answerable']} answerable + "
          f"{report['n_unanswerable']} unanswerable questions.\n\n## Retrieval by mode\n",
          md_table([{"mode": m, **{c: v.get(c) for c in cols}} for m, v in report["modes"].items()], ["mode"] + cols),
          f"\n## Gate (current: threshold={s.similarity_threshold}, coverage={s.min_coverage})\n", md_table([cur], list(cur)),
          f"\n## Best gate setting (keeps >= 90% of the {reach:.0%} of answerable questions that retrieval can reach)\n",
          md_table([best], list(best)) if best else "No setting qualifies.",
          f"\n## Retrieval failures ({len(report['failures'])})\n",
          md_table(report["failures"], ["id", "question", "top_docs", "expected"]) if report["failures"] else "None."]
    if "generation" in report:
        md += ["\n## Answer checks\n", md_table([report["generation"]], list(report["generation"]))]
    (args.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
