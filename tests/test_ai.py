import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from agents.repair_agent import propose, Review
from agents.retrieval import retrieve, augment
from core.detectors import analyze
from config import SMALL,LARGE
from gateway.learning import base,tune
from gateway.router import route
from schemas import Plan, Recommendation


class AI(unittest.TestCase):
    def test_training(self):
        prompt = "Explain duplicates"
        old = base()
        new = tune(old,[(prompt,"large")])
        self.assertFalse(np.array_equal(old.coef_,new.coef_))
        self.assertEqual(route(prompt,[SMALL,LARGE],router=old)[0],SMALL)
        self.assertEqual(route(prompt,[SMALL,LARGE],router=new)[0],LARGE)
        self.assertEqual(route(prompt,[SMALL,LARGE],"Small Model",router=new)[0],SMALL)
        with self.assertRaises(ValueError):
            tune(old,[("","large")])

    def test_sources(self):
        hits = retrieve("zirconium", "Check zirconium measurements twice.")
        self.assertIn("measurements twice",augment("zirconium",hits))
        self.assertEqual(retrieve("xyzzy"),[])

    @patch("agents.repair_agent.request")
    def test_revision(self,call):
        df = pd.DataFrame({"a":[1,1,2]})
        snapshot = df.copy()
        plan = Plan(recommendations=[Recommendation(operation="deduplicate",column="*",
                    explanation="Remove exact repeats",risk="medium")])
        call.side_effect = [plan,Review(decision="revise",reason="Check repeated rows"),
                            plan,Review(decision="accept",reason="Exact repeats only")]
        trace = []
        recs,label = propose(df,analyze(df),[],[LARGE],"Auto",trace=trace)
        self.assertEqual(label,"Validated AI suggestions")
        self.assertEqual(recs,plan.recommendations)
        self.assertIn("Check repeated rows",call.call_args_list[2].args[0])
        self.assertIn("Duplicate rows",call.call_args_list[0].args[0])
        pd.testing.assert_frame_equal(snapshot,df)

    @patch("agents.repair_agent.request")
    def test_reject(self,call):
        df = pd.DataFrame({"a":[1,1,2]})
        plan = Plan(recommendations=[Recommendation(operation="deduplicate",column="*",
                    explanation="Remove exact repeats",risk="medium")])
        call.side_effect = [plan,Review(decision="reject",reason="Insufficient context")]
        self.assertEqual(propose(df,analyze(df),[],[LARGE],"Auto")[1],"Rule-based suggestions")
        self.assertEqual(call.call_count,2)

    @patch("gateway.llm_gateway.available",return_value=[SMALL,LARGE])
    def test_tuning_ui(self,_):
        ui = AppTest.from_file("../app.py",default_timeout=90).run()
        ui.sidebar.radio[0].set_value("large")
        ui.sidebar.button[0].click().run()
        self.assertFalse(ui.exception)
        self.assertEqual(ui.session_state["training"],[("Explain duplicates","large")])
        self.assertTrue(any(SMALL in t.value and LARGE in t.value for t in ui.sidebar.text))
        ui.sidebar.button[1].click().run()
        self.assertEqual(ui.session_state["training"],[])
        self.assertTrue(any(t.value.count(SMALL)==2 for t in ui.sidebar.text))
        ui.sidebar.checkbox[0].check().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("Order Review queue" in t.value for t in ui.sidebar.text))
