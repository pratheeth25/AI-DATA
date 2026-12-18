import pandas as pd
from schemas import Plan
from core.detectors import analyze


def candidates(df, report):
    options = {}
    for i in report["issues"]:
        kind, col = i["kind"], i["columns"][0]
        op = {"duplicate":"deduplicate","whitespace":"trim","category":"normalize",
              "date format":"standardize_date","type":"convert_numeric","total":"recalculate"}.get(kind)
        if kind=="missing" and df[col].count() and col not in report["dates"]:
            from core.profiler import identifier
            if not identifier(col):
                op = "fill_median" if col in report["nums"] else "fill_mode"
                if op=="fill_median" and not report["nums"][col].count():
                    op = None
        if i["dimension"]=="Review":
            op, col = "flag","*"
        elif kind=="duplicate":
            col = "*"
        if op:
            options.setdefault((op,col),set()).update(i["rows"])
        if i["dimension"]=="Validity" or kind in ["chronology","duration"]:
            options.setdefault(("quarantine",col),set()).update(i["rows"])
    return options


def validate(plan, options):
    keys = [(r.operation,r.column) for r in plan.recommendations]
    if len(keys)!=len(set(keys)) or any(k not in options for k in keys):
        raise ValueError("Duplicate or unsupported operation for current findings")


def removed_rows(selected, options):
    return sorted({row for key in selected if key[0] in ("deduplicate","quarantine")
                   for row in options[key]})


def apply(df, report, plan, customers=None):
    plan = Plan.model_validate(plan.model_dump())
    options = candidates(df,report)
    validate(plan,options)
    out = df.copy(deep=True)
    selected = [(r.operation,r.column) for r in plan.recommendations]
    removed = removed_rows(selected, options)
    aside = df.loc[removed].copy()
    out = out.drop(index=removed)
    if out.empty:
        raise ValueError("This selection would remove every record.")
    order = ["deduplicate","quarantine","trim","normalize","convert_numeric","standardize_date",
             "fill_median","fill_mode","recalculate","flag"]
    for op,c in sorted(selected,key=lambda k:order.index(k[0])):
        if op=="trim":
            out[c] = out[c].map(lambda v: v.strip() if isinstance(v,str) else v)
        elif op=="normalize":
            out[c] = out[c].astype("string").str.strip().str.title()
        elif op=="convert_numeric":
            out[c] = report["nums"][c].loc[out.index]
        elif op=="standardize_date":
            d = report["dates"][c].loc[out.index].dt.strftime("%Y-%m-%d")
            out[c] = d.fillna(out[c])
        elif op in ("fill_mode","fill_median"):
            s = out[c].dropna()
            if s.empty:
                raise ValueError("No values left to estimate "+c)
            value = s.mode().iloc[0] if op=="fill_mode" else pd.to_numeric(s,errors="coerce").median()
            out[c] = out[c].fillna(value)
        elif op=="recalculate":
            q, price = [pd.to_numeric(out[k],errors="coerce") for k in ("quantity","unit_price")]
            mask = q.ge(0) & price.ge(0) & out.index.isin(options[(op,c)])
            out.loc[mask,c] = (q*price).round(2)[mask]
        elif op=="flag":
            name = "review_required"
            while name in out:
                name = "_"+name
            out[name] = out.index.isin(options[(op,c)])
    return out, aside, analyze(out,customers)
