"""Review saved or local queues; optional loopback model selects evidence IDs only."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

REQUIRED = {"reviews_last_3_months", "negative_last_3_months"}
ACTIONS = {"inspect_quality", "investigate_listing", "monitor", "insufficient_evidence"}


def verify(case, reply):
    if not isinstance(reply, dict) or set(reply) != {"action", "citations"}:
        raise ValueError("Unexpected response fields")
    citations = reply["citations"]
    if (not isinstance(citations, list) or not all(isinstance(c, str) for c in citations)
            or len(set(citations)) != len(citations) or not REQUIRED <= set(citations)
            or not set(citations) <= set(case["facts"])):
        raise ValueError("Evidence IDs unavailable, missing or repeated")
    if reply["action"] not in ACTIONS:
        raise ValueError("Unsupported action")
    return {"case_id": case["case_id"], "status": "needs_human_review",
            "suggested_action": reply["action"],
            "evidence": {k: case["facts"][k] for k in citations},
            "note": "Review suggestion only. Keyword mentions are not verified defects."}


def manual(case, status="manual_review"):
    return {"case_id": case["case_id"], "period": case["period"], "status": status,
            "evidence": case["facts"], "actions": sorted(ACTIONS),
            "note": "Theme counts are overlapping keyword mentions, not verified root causes. Human decides."}


def local_model(model, case):
    # Never send raw text, product ID or reviewer information.
    prompt = {"facts": case["facts"], "actions": sorted(ACTIONS), "required_ids": sorted(REQUIRED)}
    system = ("Choose a review action only; select evidence IDs from facts. "
              "Return JSON with exactly action and citations (list). "
              "Include required IDs. Do not assert defects, severity, sales, or causal outcomes. "
              "Themes are overlapping keyword matches, not verified complaints. "
              "Use insufficient_evidence if uncertain.")
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps({
        "model": model, "stream": False, "format": "json", "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": json.dumps(prompt)}]}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=90) as response:
            raw = json.loads(response.read())["message"]["content"]
        return verify(case, json.loads(raw))
    except (OSError, ValueError, KeyError, TypeError):
        return manual(case, "agent_unavailable_or_unverified")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case_id", nargs="?")
    p.add_argument("--cases", type=Path, default=Path("results/review_cases.json"))
    p.add_argument("--agent", metavar="LOCAL_MODEL")
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())
    if not args.case_id:
        print(json.dumps([{"case_id": c["case_id"], "period": c["period"]} for c in cases], indent=2))
        return
    case = next((c for c in cases if c["case_id"] == args.case_id), None)
    if case is None:
        p.error("Unknown case ID.")
    print(json.dumps(local_model(args.agent, case) if args.agent else manual(case), indent=2))


if __name__ == "__main__":
    main()
