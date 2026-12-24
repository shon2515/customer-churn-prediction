import unittest
from io import BytesIO
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from demo import demo_data
from ml import fit, predict, default_excludes, read_table, guess_target, guess_positive
from reporting import excel_report,safe_csv

class ChurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=demo_data(600)
        cls.df["TotalCharges"]=cls.df["TotalCharges"].astype("string").fillna(" ")
        cls.features=[c for c in cls.df if c not in default_excludes(cls.df.columns,"Churn")]
        cls.result=fit(cls.df,"Churn","Yes",cls.features,id_column="customerID")
    def test_fit(self):
        self.assertEqual(len(self.result.comparison),4)
        self.assertEqual(self.result.train_n+self.result.test_n,600)
        self.assertIn("TotalCharges",self.result.numeric)
        self.assertTrue(0<=self.result.metrics["ROC-AUC"]<=1)
        self.assertEqual(self.result.confusion.sum(),self.result.test_n)
    def test_predict_unseen(self):
        data=self.df.head(3).copy()
        data.loc[data.index[0],"Contract"]="Unseen"
        output=predict(self.result,data)
        self.assertEqual(len(output),3)
        self.assertTrue(output["Churn score"].between(0,1).all())
    def test_missing_feature(self):
        with self.assertRaises(ValueError):
            predict(self.result,self.df.drop(columns=[self.features[0]]))
    def test_empty_row(self):
        with self.assertRaises(ValueError):
            predict(self.result,pd.DataFrame([{c:None for c in self.features}]))
    def test_id_repeat(self):
        duplicate=self.df.copy()
        duplicate.loc[1,"customerID"]=duplicate.loc[0,"customerID"]
        with self.assertRaisesRegex(ValueError,"Repeated customer IDs"):
            fit(duplicate,"Churn","Yes",self.features,id_column="customerID")
    def test_binary_only(self):
        df=self.df.copy()
        df["Churn"]="Yes"
        with self.assertRaises(ValueError):
            fit(df,"Churn","Yes",self.features)
    def test_guess(self):
        self.assertEqual(guess_target(["a","Attrition_Flag"]),"Attrition_Flag")
        self.assertEqual(guess_positive(["Existing Customer","Attrited Customer"]),"Attrited Customer")
        self.assertIn("Naive_Bayes_Classifier_Flag",default_excludes(["Naive_Bayes_Classifier_Flag"],"Attrition_Flag"))
    def test_csv(self):
        df=read_table("test.csv",b"Churn,MonthlyCharges,TotalCharges\nYes,20, \nNo,30,90\n")
        self.assertTrue(pd.isna(df["TotalCharges"].iloc[0]))
    def test_excel(self):
        book=load_workbook(BytesIO(excel_report(self.result,predict(self.result,self.df.head(4)))))
        self.assertIn("New predictions",book.sheetnames)
        self.assertIn("Held-out metrics",book.sheetnames)
    def test_safe_csv(self):
        self.assertIn("'=1+1",safe_csv(pd.DataFrame({"Text":["=1+1"]})).decode("utf-8-sig"))

if __name__=="__main__":
    unittest.main()
