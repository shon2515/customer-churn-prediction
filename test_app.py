import unittest
from streamlit.testing.v1 import AppTest
class AppTests(unittest.TestCase):
    def test_complete_demo(self):
        at=AppTest.from_file("app.py",default_timeout=60).run()
        self.assertFalse(at.exception)
        at.sidebar.radio[1].set_value("Data Quality").run()
        self.assertFalse(at.exception)
        at.sidebar.radio[1].set_value("Churn Analysis").run()
        self.assertFalse(at.exception)
        at.sidebar.radio[1].set_value("Train & Evaluate").run()
        self.assertFalse(at.exception)
        next(b for b in at.button if b.label=="Train models").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success)
        at.sidebar.radio[1].set_value("Predict").run()
        self.assertFalse(at.exception)
        next(b for b in at.button if b.label=="Predict customer").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.dataframe)
        at.sidebar.radio[1].set_value("Export").run()
        self.assertFalse(at.exception)
if __name__=="__main__":
    unittest.main()
