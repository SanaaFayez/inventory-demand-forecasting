import json
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
import numpy as np
import pandas as pd
import joblib
from database import create_database,sales_frame,open_readonly
from forecasting import make_features,split_features,next_features,restock,forecast_inventory
from build_demo import build,evaluate
from app import create_app
from evaluate_model import evaluate_saved

class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.tmp.name)
        cls.report=build(cls.path)
        cls.db=cls.path/"inventory.sqlite"
        cls.frame=make_features(sales_frame(cls.db))
        cls.model=joblib.load(cls.path/"model.joblib")
        cls.client=create_app(cls.path).test_client()
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_data_counts(self):
        self.assertEqual(len(sales_frame(self.db)),1872)
        self.assertEqual(sales_frame(self.db).sku.nunique(),12)
    def test_same_seed(self):
        other=self.path/"other.sqlite";create_database(other)
        pd.testing.assert_frame_equal(sales_frame(self.db),sales_frame(other))
    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):create_database(self.db)
    def test_db_integrity(self):
        with closing(open_readonly(self.db)) as con:
            self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0],"ok")
            self.assertEqual(con.execute("PRAGMA foreign_key_check").fetchall(),[])
    def test_read_only(self):
        with closing(open_readonly(self.db)) as con:
            with self.assertRaises(Exception): con.execute("DELETE FROM product")
    def test_temporal_split(self):
        train,val,test=split_features(self.frame)
        self.assertEqual([len(x) for x in (train,val,test)],[1440,192,192])
        self.assertLess(train.week.max(),val.week.min())
        self.assertLess(val.week.max(),test.week.min())
    def test_lags_use_past_only(self):
        s=sales_frame(self.db)
        a=make_features(s)
        changed=s.copy();changed.loc[changed.week>=140,"units"]+=10000
        b=make_features(changed)
        cols=["lag1","lag2","lag4","rolling4"]
        pd.testing.assert_frame_equal(a.loc[a.week==140,cols],b.loc[b.week==140,cols])
    def test_next_week_features(self):
        next_frame=next_features(self.db)
        self.assertEqual(len(next_frame),12)
        self.assertEqual(set(next_frame.week),{156})
        self.assertTrue(next_frame.units.isna().all())
    def test_restock_pack_rounding(self):
        self.assertEqual(restock(20.2,9,2,5,6),(21,26,18))
    def test_restock_no_shortage(self):
        self.assertEqual(restock(10,100,5,4,6)[2],0)
    def test_restock_invalid(self):
        with self.assertRaises(ValueError):restock(-1,0,0,0,1)
    def test_metrics_known(self):
        self.assertEqual(evaluate([10,20],[12,18])["mae"],2)
    def test_model_selected_on_validation(self):
        self.assertEqual(self.report["selected_model"],min(self.report["validation_models"],key=lambda k:self.report["validation_models"][k]["mae"]))
    def test_predict_inventory(self):
        result=forecast_inventory(self.model,self.db)
        self.assertEqual(len(result),12)
        for r in result:
            self.assertGreaterEqual(r["suggested_replenishment_units"],0)
            self.assertEqual(r["suggested_replenishment_units"]%r["pack_size"],0)
    def test_dashboard(self):
        response=self.client.get("/")
        self.assertEqual(response.status_code,200)
        self.assertIn(b"Inventory Intelligence",response.data)
        self.assertIn(b"SYNTHETIC DEMO",response.data)
    def test_product_api(self):
        data=self.client.get("/api/products").get_json()
        self.assertEqual(len(data["products"]),12)
    def test_forecast_api(self):
        result=self.client.get("/api/forecast/PKG-001")
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.get_json()["sku"],"PKG-001")
    def test_history_and_validation(self):
        self.assertEqual(len(self.client.get("/api/history/PKG-001?weeks=4").get_json()["history"]),4)
        for value in ("0","53","bad"):self.assertEqual(self.client.get("/api/history/PKG-001?weeks="+value).status_code,400)
    def test_unknown_and_injection(self):
        self.assertEqual(self.client.get("/api/forecast/unknown").status_code,404)
        self.assertEqual(self.client.get("/api/history/%27%20OR%201=1").status_code,404)
    def test_readonly_api(self):
        self.assertEqual(self.client.post("/api/inventory").status_code,405)
    def test_saved_model_reproduces_metrics(self):
        result=evaluate_saved(self.path)
        self.assertEqual(result['holdout'],self.report['holdout'])
        self.assertEqual(result['holdout_baseline'],self.report['holdout_baseline'])
    def test_metrics_endpoint(self):
        data=self.client.get("/api/metrics").get_json()
        self.assertEqual(data["test_rows"],192)
        self.assertEqual(data["holdout"],self.report["holdout"])

if __name__=="__main__":unittest.main()
