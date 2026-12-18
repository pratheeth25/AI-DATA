import unittest
import pandas as pd
from core.detectors import analyze
from config import DATA
from utils.evaluation import metrics


class Detectors(unittest.TestCase):
    def test_demo(self):
        df = pd.read_csv(DATA/"orders.csv")
        self.assertEqual(df.shape,(10000,18))
        result = analyze(df,pd.read_csv(DATA/"customers.csv").customer_id)
        m = metrics(result["issues"]).set_index("Detector")
        for name in ["missing","duplicate","foreign key","negative","type","category","date format","chronology","total"]:
            self.assertEqual(m.loc[name,"F1"],1,name)
        self.assertNotIn("customer_id",result["nums"])

    def test_custom(self):
        df = pd.DataFrame({"user_id":range(30),"customer_id":range(30),"x":[1]*29+[900]})
        result = analyze(df)
        self.assertEqual(list(result["nums"]),["x"])
        self.assertEqual([i["kind"] for i in result["issues"]],["IQR"])
        self.assertEqual(result["scores"]["Overall"],100)
