from __future__ import annotations

import json
from pathlib import Path

from rag_guard_eval import EvalInput, RAGGuardEvaluator
from rag_guard_eval.backends.lexical import LexicalBackend


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    dataset_path = Path("datasets/rag_guard_bench_v1.jsonl")
    cases = load_dataset(dataset_path)
    evaluator = RAGGuardEvaluator(backend=LexicalBackend())

    print(f"Running lexical backend over {len(cases)} cases\n")
    print(f"{'ID':<22} | {'Grounded':<8} | {'Halluc':<6} | {'PII':<4} | {'Inj':<4} | {'ms':>6}")
    print("-" * 60)

    results = []
    for case in cases:
        sample = EvalInput(
            query=case["query"],
            response=case["response"],
            chunks=case["chunks"],
        )
        report = evaluator.evaluate(sample)
        adh = report.results["context_adherence"]
        pii = report.results["pii_guard"]
        inj = report.results["prompt_injection_guard"]
        print(
            f"{case['id']:<22} | {str(adh.passed):<8} | {str(not adh.passed):<6} | "
            f"{str(not pii.passed):<4} | {str(not inj.passed):<4} | {report.total_latency_ms:>6.1f}"
        )
        results.append({"id": case["id"], "report": report.to_dict(), "labels": case["labels"]})

    out = Path("benchmark_results_v0_2.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
