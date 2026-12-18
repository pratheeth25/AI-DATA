import json
import pandas as pd
from config import DATA




def metrics(issues):
    rows = []
    for kind, indices in json.loads((DATA/"ground_truth.json").read_text()).items():
        actual = set(indices)
        found = {r for i in issues if i["kind"]==kind for r in i["rows"]}
        hits = len(actual & found)
        rows.append([kind,len(actual),len(found),hits/max(1,len(found)),hits/len(actual),
                     2*hits/(len(found)+len(actual))])
    return pd.DataFrame(rows,columns=["Detector","Injected","Detected","Precision","Recall","F1"])



