"""LLM-as-judge retrieval eval reporting Mean Reciprocal Rank (MRR)."""

from __future__ import annotations

import json
from statistics import mean

from rag.ask import retrieve
from rag.config import EVAL_REPORT, GOLD_PATH
from rag.llm import LLMError, backend_name, complete, parse_json_object

JUDGE_SYSTEM = (
    "You are a retrieval judge for an insurance claim file. "
    "Decide if a chunk contains information that helps answer the question. "
    "Return ONLY JSON: {\"relevant\": true or false, \"reason\": \"short\"}."
)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, chunk_id in enumerate(ranked_ids, 1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def judge_chunk(question: str, chunk: dict) -> dict:
    meta = chunk.get("metadata") or {}
    prompt = (
        f"Question: {question}\n"
        f"chunk_id: {chunk['id']}\n"
        f"title: {meta.get('title')}\n"
        f"text: {meta.get('text')}\n"
    )
    raw = complete(prompt, system=JUDGE_SYSTEM, temperature=0.0, max_tokens=120)
    try:
        parsed = parse_json_object(raw)
    except (LLMError, json.JSONDecodeError):
        lowered = raw.lower()
        parsed = {
            "relevant": "true" in lowered and "false" not in lowered.split("relevant")[-1][:20],
            "reason": raw[:240],
        }
    return {
        "chunk_id": chunk["id"],
        "relevant": bool(parsed.get("relevant")),
        "reason": str(parsed.get("reason") or "")[:400],
        "raw": raw[:500],
    }


def acl_isolation_check(top_k: int = 5) -> dict:
    """A claimant querying a claim they are not granted must get zero chunks."""
    probe = "What is the status and who is the claimant?"
    leaked = retrieve(probe, top_k=top_k, allowed_claim_ids=["NC-9999-0000"])
    return {
        "probe": probe,
        "fake_claim_id": "NC-9999-0000",
        "returned_chunks": [h["id"] for h in leaked],
        "passed": len(leaked) == 0,
    }


def evaluate(top_k: int = 5, allowed_claim_ids: list[str] | None = None) -> dict:
    gold = json.loads(GOLD_PATH.read_text())
    if allowed_claim_ids is None and gold.get("claim_id"):
        allowed_claim_ids = [gold["claim_id"]]
    rows = []
    gold_rrs = []
    judge_rrs = []
    agreements = []

    for item in gold["questions"]:
        hits = retrieve(item["question"], top_k=top_k, allowed_claim_ids=allowed_claim_ids)
        ranked_ids = [h["id"] for h in hits]
        gold_ids = set(item["relevant_chunk_ids"])
        gold_rr = reciprocal_rank(ranked_ids, gold_ids)
        gold_rrs.append(gold_rr)

        judged = []
        judge_relevant = set()
        for hit in hits:
            decision = judge_chunk(item["question"], hit)
            judged.append(decision)
            if decision["relevant"]:
                judge_relevant.add(decision["chunk_id"])
        judge_rr = reciprocal_rank(ranked_ids, judge_relevant)
        judge_rrs.append(judge_rr)

        gold_first = next((cid for cid in ranked_ids if cid in gold_ids), None)
        judge_first = next((cid for cid in ranked_ids if cid in judge_relevant), None)
        agreements.append(gold_first == judge_first)

        rows.append({
            "id": item["id"],
            "question": item["question"],
            "gold_chunk_ids": item["relevant_chunk_ids"],
            "retrieved": ranked_ids,
            "gold_rr": gold_rr,
            "judge_rr": judge_rr,
            "judge": judged,
        })

    report = {
        "llm": backend_name(),
        "top_k": top_k,
        "n": len(rows),
        "mrr_gold": mean(gold_rrs) if gold_rrs else 0.0,
        "mrr_llm_judge": mean(judge_rrs) if judge_rrs else 0.0,
        "judge_gold_first_hit_agreement": (
            sum(agreements) / len(agreements) if agreements else 0.0
        ),
        "acl_isolation": acl_isolation_check(top_k=top_k),
        "questions": rows,
    }
    return report


def write_report(report: dict) -> None:
    lines = [
        "# LLM-as-judge MRR evaluation",
        "",
        f"- LLM: `{report['llm']}`",
        f"- Questions: {report['n']}",
        f"- Top-k: {report['top_k']}",
        f"- **MRR (gold labels):** {report['mrr_gold']:.3f}",
        f"- **MRR (LLM-as-judge):** {report['mrr_llm_judge']:.3f}",
        f"- Judge vs gold first-relevant agreement: {report['judge_gold_first_hit_agreement']:.3f}",
        "",
        "MRR is the mean of 1/rank of the first relevant chunk, or 0 if none of the top-k are relevant.",
        "",
        "## ACL isolation check",
        "",
        f"- Probe (unauthorized claim `{report['acl_isolation']['fake_claim_id']}`): "
        f"{report['acl_isolation']['probe']}",
        f"- Returned chunks: `{report['acl_isolation']['returned_chunks'] or 'none'}`",
        f"- **Result: {'PASS' if report['acl_isolation']['passed'] else 'FAIL'}** "
        f"(a session must never retrieve chunks outside its granted claims)",
        "",
    ]
    for row in report["questions"]:
        lines.append(f"## {row['id']}: {row['question']}")
        lines.append("")
        lines.append(f"- Gold chunks: `{', '.join(row['gold_chunk_ids'])}`")
        lines.append(f"- Retrieved: `{', '.join(row['retrieved'])}`")
        lines.append(f"- Gold RR: {row['gold_rr']:.3f}")
        lines.append(f"- Judge RR: {row['judge_rr']:.3f}")
        for decision in row["judge"]:
            flag = "yes" if decision["relevant"] else "no"
            lines.append(
                f"  - `{decision['chunk_id']}` relevant={flag} — {decision['reason']}"
            )
        lines.append("")
    EVAL_REPORT.write_text("\n".join(lines))
    print("\n".join(lines[:20]))
    print(f"[done] wrote {EVAL_REPORT}")


if __name__ == "__main__":
    result = evaluate()
    write_report(result)
    (EVAL_REPORT.parent / "mrr_eval.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                "mrr_gold": result["mrr_gold"],
                "mrr_llm_judge": result["mrr_llm_judge"],
                "agreement": result["judge_gold_first_hit_agreement"],
                "llm": result["llm"],
            },
            indent=2,
        )
    )
