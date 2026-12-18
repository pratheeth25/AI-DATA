import pandas as pd
from core.profiler import profile
from core.anomaly import detect
from core.scoring import score


def analyze(df, customers=None):
    p = profile(df)
    nums, dates = p["nums"], p["dates"]
    issues = []

    def add(kind, cols, mask, dim="Validity", method="Rule"):
        rows = df.index[pd.Series(mask,index=df.index).fillna(False).astype(bool)].tolist()
        if rows:
            issues.append(dict(kind=kind, columns=cols, rows=rows, dimension=dim, method=method,
                               severity="Medium" if dim=="Review" or kind in ("category","date format","whitespace") else "High",
                               example=str(df.loc[rows[0],cols[:3]].tolist())[:120]))

    add("duplicate", list(df), df.duplicated(), "Uniqueness")
    for c,s in df.items():
        add("missing", [c], s.isna(), "Completeness")
        if c in nums:
            x = nums[c]
            add("type", [c], s.notna() & x.isna())
            if c in ("quantity","unit_price","total_amount","product_weight","shipping_cost","delivery_duration"):
                add("negative", [c], x < 0)
            if c == "customer_rating":
                add("rating", [c], x.notna() & ~x.between(1,5))
        if c in dates:
            add("invalid date",[c],s.notna() & dates[c].isna())
            add("date format",[c],dates[c].notna() & s.astype("string").ne(dates[c].dt.strftime("%Y-%m-%d")), "Consistency")
        if pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
            t = s.astype("string")
            add("whitespace", [c], t.ne(t.str.strip()), "Consistency")
            if c == "product_category":
                add("category",[c],t.ne(t.str.strip().str.title()), "Consistency")
    if customers is not None and "customer_id" in df:
        s = df.customer_id
        add("foreign key",["customer_id"],s.notna() & ~s.isin(customers))
    cols = ["total_amount","quantity","unit_price"]
    if set(cols) <= set(nums):
        valid = nums.quantity.ge(0) & nums.unit_price.ge(0)
        expected = (nums.quantity * nums.unit_price).round(2)
        add("total",cols,valid & (nums.total_amount-expected).abs().gt(.005),"Consistency")
    for a,b in [("order_date","shipment_date"),("shipment_date","delivery_date"),("order_date","delivery_date")]:
        if a in dates and b in dates:
            add("chronology",[a,b], dates[a]>dates[b],"Consistency")
    if {"shipment_date","delivery_date"} <= dates.keys() and "delivery_duration" in nums:
        add("duration",["delivery_duration","shipment_date","delivery_date"],
            ((dates["delivery_date"]-dates["shipment_date"]).dt.days-nums.delivery_duration).abs()>0,"Consistency")
    detect(nums,add)
    return dict(**p, issues=issues, scores=score(df,issues))
