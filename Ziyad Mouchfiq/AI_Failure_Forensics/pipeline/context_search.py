import json
from pathlib import Path

from sdk.tracer import trace_step
from pipeline.failure_injection import inject_failure

KB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "knowledge_base.json"
)


@trace_step("context_search", 2)
def context_search(extraction_result, failure_type=None):

    if failure_type is not None:
        return inject_failure(
            "context_search",
            failure_type
        )

    intent = extraction_result.get("intent")

    with open(KB_PATH, "r", encoding="utf-8") as file:
        knowledge_base = json.load(file)

    results = [
        item for item in knowledge_base
        if item["intent"] == intent
    ]

    return results