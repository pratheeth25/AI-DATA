import unittest
import pandas as pd
from core.detectors import analyze
from core.repair import apply
from agents.repair_agent import propose
from schemas import Plan


class Repairs(unittest.TestCase):
    def test_approved(self):
        df = pd.DataFrame({"quantity":[2,2,1],"unit_price":[3,3,5],"total_amount":[1,1,5],
                           "product_category":[" home "," home ","Tools"],"x":[2,2,None]})
        old = df.copy()
        report = analyze(df)
        recs,_ = propose(df,report,[],[], "Auto", True)
        plan = Plan(recommendations=recs)
        out,aside,new = apply(df,report,plan)
        pd.testing.assert_frame_equal(old,df)
        self.assertEqual(len(aside),1)
        self.assertEqual(out.total_amount.tolist(),[6,5])
        self.assertEqual(out.product_category.iloc[0],"Home")
        self.assertEqual(new["scores"]["Overall"],100)
        plan.recommendations[0].column="unknown"
        with self.assertRaises(ValueError):
            apply(df,report,plan)

    def test_flag(self):
        df = pd.DataFrame({"x":[1]*20+[90]})
        report = analyze(df)
        recs,_ = propose(df,report,[],[],"Auto", True)
        out,_,_ = apply(df,report,Plan(recommendations=[r for r in recs if r.operation=="flag"]))
        self.assertEqual(len(out),21)
        self.assertTrue(out.review_required.iloc[-1])

