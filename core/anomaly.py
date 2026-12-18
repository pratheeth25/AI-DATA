import numpy as np
from sklearn.ensemble import IsolationForest


def detect(nums, add):
    x = nums.loc[:, nums.nunique() > 1]
    if len(x) < 5:
        return
    for c, s in x.items():
        a, b = s.quantile([.25,.75])
        add("IQR", [c], (s < a-1.5*(b-a)) | (s > b+1.5*(b-a)), "Review", "IQR")
    if x.shape[1] >= 2 and len(x) >= 20:
        model = IsolationForest(n_estimators=64, random_state=42)
        values = x.fillna(x.median())
        scores = -model.fit(values).score_samples(values)
        a,b = np.quantile(scores,[.25,.75])
        add("Isolation Forest", list(x), scores > b+1.5*(b-a), "Review", "ML")



