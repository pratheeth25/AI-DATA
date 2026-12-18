import json
from config import DATA
from gateway.llm_gateway import available, request
from gateway.router import models
from schemas import Recommendation

TASKS = [
    ("Exact duplicate rows. Use * as column.","deduplicate","*"),
    ("Surrounding spaces in supplier_name.","trim","supplier_name"),
    ("Mixed date formats in order_date.","standardize_date","order_date"),
    ("total_amount differs from quantity times unit_price.","recalculate","total_amount"),
    ("Flag unusual rows for review. Use * as column.","flag","*")
]


def benchmark(history,names):
    results = []
    for choice in ["Small Model","Large Model"]:
        for task,op,c in TASKS:
            plan = request("Recommend exactly one repair with a brief explanation. "+task,
                           history,names,choice,Recommendation,retry=False)
            log = history[-1]
            correct = bool(plan and (plan.operation,plan.column)==(op,c))
            results.append(dict(model=log["model"],task=task,seconds=log["seconds"],
                                valid=log["valid"],correct=correct))
    return results


if __name__ == "__main__":
    names = available()
    if not names or not all(models(names)):
        raise SystemExit("Two local models required")
    history = []
    results = benchmark(history,names)
    DATA.mkdir(exist_ok=True)
    (DATA/"benchmark.json").write_text(json.dumps(dict(results=results,history=history),indent=2))
    print(results)

