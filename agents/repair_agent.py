import json
from core.repair import candidates, validate
from gateway.llm_gateway import request
from schemas import Plan, Recommendation

GUIDE = {
    "fill_median": ("Use the median for missing numbers.", "medium"),
    "fill_mode": ("Use the most frequent value for blanks.", "medium"),
    "deduplicate": ("Keep the first exact copy and set repeats aside.", "medium"),
    "normalize": ("Trim and title-case product categories.", "low"),
    "trim": ("Remove leading and trailing spaces.", "low"),
    "convert_numeric": ("Parse numbers and replace unparseable values with blanks.", "high"),
    "standardize_date": ("Convert parseable timestamps to UTC dates, discarding time.", "medium"),
    "recalculate": ("Correct mismatched totals using nonnegative quantity and price.", "medium"),
    "quarantine": ("Set aside rows failing validity or date relationship checks for this field.", "high"),
    "flag": ("Mark statistical and ML findings for review.", "low")
}



from typing import Literal
from pydantic import BaseModel, Field
from agents.retrieval import retrieve, augment


class Review(BaseModel):
    decision: Literal["accept","revise","reject"]
    reason: str = Field(min_length=1,max_length=250)


def team(allowed, report, history, names, choice, router, extra, trace):
    # Each agent has its own context. Only checked proposals pass to the reviewer.
    issues = " ".join(dict.fromkeys(i["kind"] for i in report["issues"]))
    evidence = retrieve(issues+" "+" ".join(c.replace("_"," ") for _,c in allowed),extra)
    trace.append(("Retriever",evidence))
    pairs = [[op,c,len(rows)] for (op,c),rows in list(allowed.items())[:16] if len(c)<=80]
    if not pairs:
        return None
    scope = {(op,c):allowed[op,c] for op,c,_ in pairs}
    feedback = ""
    for turn in range(2):
        prompt = ("Plan repairs. Choose 1 to 3 distinct [operation,column] pairs from these "
                  "[operation,column,count] options. Give brief reasons and a risk for each. "
                  +json.dumps(pairs,ensure_ascii=False)+"\n"+feedback)
        def check(plan):
            validate(plan,scope)
            if len(plan.recommendations)>3:
                raise ValueError("At most three repairs allowed")
        plan = request(augment(prompt,evidence),history,names,choice,Plan,check,
                       router=router,task="Plan repairs for "+issues)
        if not plan:
            trace.append(("Planner","No valid proposal. Returning to manual selection."))
            return None
        trace.append(("Planner",plan.model_dump_json()))
        actions = [(r.operation,r.column,GUIDE[r.operation][0],len(scope[r.operation,r.column]))
                   for r in plan.recommendations]
        if not any(r.operation in {"deduplicate","quarantine","convert_numeric","standardize_date"}
                   for r in plan.recommendations):
            trace.append(("Coordinator","No row removal, numeric coercion or date truncation proposed."))
            return plan
        audit_hits = retrieve(" ".join(a[2] for a in actions),extra,2)
        trace.append(("Reviewer evidence",audit_hits))
        audit = ("Audit these proposed [operation,column,effect,row count] actions before human approval. "
                 "Accept supported actions, revise avoidable risks, reject unsafe plans. "
                 "Give a short reason. Actions: "+json.dumps(actions,ensure_ascii=False))
        review = request(augment(audit,audit_hits),history,names,choice,Review,
                         router=router,task="Audit the repair plan",planning=True)
        if not review:
            trace.append(("Reviewer","Review failed. No AI proposal released."))
            return None
        trace.append(("Reviewer",review.decision+" · "+review.reason))
        if review.decision=="accept":
            return plan
        if review.decision=="reject":
            return None
        feedback = "Revise "+json.dumps([(a[0],a[1]) for a in actions])+" based on feedback: "+review.reason
    trace.append(("Coordinator","Revision limit reached."))
    return None


def propose(df, report, history, names, choice, offline=False, router=None, extra="", trace=None):
    allowed = candidates(df,report)
    if not allowed:
        return [], "No supported repairs"
    if not offline:
        plan = team(allowed,report,history,names,choice,router,extra,trace if trace is not None else [])
        if plan:
            return plan.recommendations, "Validated AI suggestions"
    return [Recommendation(operation=op,column=c,explanation=GUIDE[op][0],risk=GUIDE[op][1])
            for op,c in allowed], "Rule-based suggestions"
