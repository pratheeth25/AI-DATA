import re
import pandas as pd


def identifier(c):
    return bool(re.search(r"(?i)(^id$|[ _-](id|code|key)$|^(order|customer|product|user)id$)|Id$|ID$", c))


def profile(df):
    numeric, dates, distributions = {}, {}, {}
    rows = []
    for c, s in df.items():
        kind = str(s.dtype)
        if not identifier(c) and not pd.api.types.is_bool_dtype(s):
            x = pd.to_numeric(s, errors="coerce").replace([float("inf"), -float("inf")], float("nan"))
            if c in {"quantity","unit_price","total_amount","product_weight","shipping_cost","delivery_duration","customer_rating"} or (s.count() and x.count() >= .85*s.count()):
                numeric[c] = x.astype(float)
                kind = "numeric"
            elif c.lower().endswith("date"):
                dates[c] = pd.to_datetime(s.astype("string"), format="mixed", errors="coerce", utc=True)
                kind = "date"
            elif s.nunique() <= 100:
                distributions[c] = s.value_counts().rename("count")
                kind = "category"
        rows.append([c,kind,s.isna().sum(),s.nunique()])
    nums = pd.DataFrame(numeric, index=df.index)
    return dict(fields=pd.DataFrame(rows,columns=["Column","Inferred","Missing","Distinct"]),
                nums=nums, dates=dates, categories=distributions,
                stats=nums.describe().T if numeric else pd.DataFrame())
