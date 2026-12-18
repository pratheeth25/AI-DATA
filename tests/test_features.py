import io
import unittest
from unittest.mock import patch
import pandas as pd
from streamlit.testing.v1 import AppTest
from core.detectors import analyze
from core.repair import apply
from agents.repair_agent import propose
from schemas import Plan, Recommendation
from config import LARGE


class Features(unittest.TestCase):
    def test_every_operation(self):
        df = pd.DataFrame(dict(quantity=["2","bad","3","-1","2","2","2"],
            unit_price=[3]*7,total_amount=[1,3,9,3,6,6,6],
            order_date=["2025/01/01"]*7, product_category=[" home "]*7,
            note=[" A "," A ",None," A "," A "," A "," A "],
            customer_rating=[1,2,None,4,3,3,3], cost=[1,1,1,1,1,1,900]))
        original = df.copy()
        report = analyze(df)
        options,_ = propose(df,report,[],[],"Auto",offline=True)
        self.assertEqual({r.operation for r in options},{"fill_mode","fill_median","trim",
            "deduplicate","normalize","standardize_date","convert_numeric","recalculate","quarantine","flag"})
        def run(*ops):
            selected = [r for r in options if r.operation in ops]
            return apply(df,report,Plan(recommendations=selected))
        out,aside,after = run("fill_mode","fill_median","trim","normalize","standardize_date",
                              "convert_numeric","recalculate","flag")
        self.assertTrue(aside.empty)
        self.assertEqual(out.note.iloc[2],"A")
        self.assertEqual(out.customer_rating.iloc[2],3)
        self.assertEqual(out.product_category.iloc[0],"Home")
        self.assertEqual(out.order_date.iloc[0],"2025-01-01")
        self.assertTrue(pd.isna(out.quantity.iloc[1]))
        self.assertEqual(out.total_amount.iloc[0],6)
        self.assertTrue(out.review_required.iloc[-1])
        self.assertGreater(after["scores"]["Overall"],report["scores"]["Overall"])
        clean,removed,_ = run("quarantine","deduplicate")
        self.assertEqual(set(removed.index),{1,3,5})
        self.assertEqual(len(clean),4)
        pd.testing.assert_frame_equal(df,original)
        exported = pd.read_csv(io.StringIO(clean.to_csv(index=False)))
        self.assertEqual(list(exported),list(df))

    def test_no_forced_anomalies(self):
        df = pd.DataFrame({"x":[1,1,2,2]*20,"y":[1,2,1,2]*20})
        self.assertFalse(any(i["method"]=="ML" for i in analyze(df)["issues"]))

    @patch("agents.repair_agent.request")
    def test_simple_plan_skips_reviewer(self,call):
        df = pd.DataFrame({"name":[" abc ","def"]})
        call.return_value = Plan(recommendations=[Recommendation(operation="trim",
            column="name",explanation="Trim spaces",risk="low")])
        plan,_ = propose(df,analyze(df),[],[LARGE],"Auto")
        self.assertEqual(plan[0].operation,"trim")
        self.assertEqual(call.call_count,1)

    @patch("gateway.llm_gateway.available",return_value=None)
    def test_upload_filters_offline_and_export(self,_):
        ui = AppTest.from_file("../app.py",default_timeout=90).run()
        def find(elements,label):
            return next(item for item in elements if item.label.startswith(label))
        self.assertTrue(find(ui.button,"Generate AI").disabled)
        ui.multiselect[1].select("ML").run()
        self.assertTrue(any("Isolation Forest" in str(d.value) for d in ui.dataframe))
        ui.multiselect[0].select("High").run()
        self.assertTrue(any("No matching" in i.value for i in ui.info))
        file = find(ui.file_uploader,"Upload a CSV")
        file.upload("sample.csv",b"user_id,city,amount\n001,NA,3\n002, abc ,4\n003, ,\n","text/csv").run()
        self.assertFalse(ui.exception)
        df = ui.session_state["df"]
        self.assertEqual(df.user_id.iloc[0],"001")
        self.assertEqual(df.city.iloc[0],"NA")
        self.assertTrue(pd.isna(df.city.iloc[2]))
        find(ui.button,"Show rule").click().run()
        self.assertTrue(find(ui.button,"Apply Approved").disabled)
        find(ui.checkbox,"trim").check().run()
        find(ui.button,"Apply Approved").click().run()
        self.assertEqual(ui.session_state["df"].city.iloc[1],"abc")
        self.assertTrue(find(ui.get("download_button"),"Download cleaned"))
        find(ui.button,"Reset dataset").click().run()
        self.assertEqual(ui.session_state["df"].city.iloc[1]," abc ")
        find(ui.button,"Load Demo").click().run()
        self.assertEqual(len(ui.session_state["df"]),10000)
        self.assertFalse(ui.exception)

    def test_custom_notes_and_batch(self):
        ui = AppTest.from_file("../app.py",default_timeout=90).run()
        ui.sidebar.file_uploader[0].upload("guide.md",b"Deduplicate identical rows.","text/markdown").run()
        ui.sidebar.file_uploader[1].upload("examples.csv",b"prompt,tier\nExplain duplicates,large\n","text/csv").run()
        ui.sidebar.button[0].click().run()
        self.assertEqual(ui.session_state["training"],[("Explain duplicates","large")])
        self.assertFalse(ui.exception)
