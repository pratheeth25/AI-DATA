def score(df, issues):
    n = max(len(df),1)
    dims = {"Completeness": 100*(1-df.isna().sum().sum() / max(df.size,1)),
            "Uniqueness": 100*(1-df.duplicated().sum()/n)}
    for name in ["Validity","Consistency"]:
        bad = {r for i in issues if i["dimension"] == name for r in i["rows"]}
        dims[name] = 100*(1-len(bad)/n)
    return {"Overall": sum(dims.values())/4, **dims}
