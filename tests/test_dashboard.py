import unittest
from streamlit.testing.v1 import AppTest


class Dashboard(unittest.TestCase):
    def test_workflow(self):
        app = AppTest.from_file("../app.py",default_timeout=90).run()
        self.assertFalse(app.exception)
        def click(label):
            next(b for b in app.button if b.label==label).click().run()
            self.assertFalse(app.exception)
        click("Show rule-based repairs")
        next(b for b in app.checkbox if "deduplicate" in b.label).check().run()
        self.assertTrue(any("100 unique rows" in msg.value for msg in app.warning))
        click("Apply Approved Repairs")
        self.assertTrue(any("set-aside" in item.label for item in app.get("download_button")))
        self.assertEqual(len(app.session_state["df"]),9900)
        click("Reset dataset")
        self.assertEqual(len(app.session_state["df"]),10000)

