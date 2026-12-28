"""Build a new deterministic synthetic SQLite dataset, train and evaluate."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from database import BASE, SEED, WEEKS, create_database, sales_frame
from forecasting import FEATURES,CATEGORICAL,NUMERIC,VALID_START,TEST_START,make_features,split_features,last_week_forecast,forecast_units,forecast_inventory

def evaluate(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    return {"mae":float(mean_absolute_error(y,p)),"rmse":float(np.sqrt(mean_squared_error(y,p))),"wape":float(np.abs(y-p).sum()/y.sum())}

def pipelines():
    def pre(scale):
        return ColumnTransformer([("cat",OneHotEncoder(handle_unknown="error",sparse_output=False),CATEGORICAL),("num",StandardScaler() if scale else "passthrough",NUMERIC)])
    return {"Ridge regression":make_pipeline(pre(True),Ridge(alpha=5)),
            "Random forest":make_pipeline(pre(False),RandomForestRegressor(n_estimators=120,min_samples_leaf=4,max_features=.85,random_state=SEED,n_jobs=1)),
            "Gradient boosting":make_pipeline(pre(False),HistGradientBoostingRegressor(max_iter=120,learning_rate=.08,max_leaf_nodes=15,l2_regularization=1,random_state=SEED))}

def build(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp=Path(tmp);db=tmp/"inventory.sqlite"
        create_database(db)
        sales=sales_frame(db);frame=make_features(sales)
        train,valid,test=split_features(frame)
        baseline_val=evaluate(valid.units,last_week_forecast(valid))
        model_scores={};models={}
        for name,model in pipelines().items():
            model.fit(train[FEATURES],train.units)
            models[name]=model
            model_scores[name]=evaluate(valid.units,forecast_units(model,valid))
        selected=min(model_scores,key=lambda key:model_scores[key]["mae"])
        model=models[selected]
        test_pred=forecast_units(model,test)
        result={"data":"100% synthetic, not employer information","seed":SEED,"weeks":WEEKS,"products":int(sales.sku.nunique()),
                "observations":len(sales),"train_rows":len(train),"validation_rows":len(valid),"test_rows":len(test),
                "validation_start":valid.week_start.min(),"test_start":test.week_start.min(),"holdout_end":test.week_start.max(),
                "training_weeks":"4–123 (first four weeks form lags)","validation_weeks":"124–139","holdout_weeks":"140–155",
                "forecast_protocol":"One-week ahead, historical actuals available through preceding week; planned promotions known.",
                "validation_baseline":baseline_val,"validation_models":model_scores,"selected_model":selected,
                "holdout":evaluate(test.units,test_pred),"holdout_baseline":evaluate(test.units,last_week_forecast(test)),
                "versions":{"scikit_learn":sklearn.__version__,"numpy":np.__version__}}
        # Calculate per-SKU results from aligned arrays, never refit on holdout.
        aligned=test[["sku","units"]].reset_index(drop=True).assign(pred=test_pred)
        result["per_sku"]={sku:evaluate(g.units,g.pred) for sku,g in aligned.groupby("sku")}
        # The deployed demonstration uses the identical model selected on training only.
        forecast_inventory(model,db)
        joblib.dump(model,tmp/"model.joblib")
        result["model_sha256"]=hashlib.sha256((tmp/"model.joblib").read_bytes()).hexdigest()
        (tmp/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        for name in ("inventory.sqlite","model.joblib","metrics.json"):
            (tmp/name).replace(output/name)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=BASE/"artifacts")
    args=parser.parse_args()
    print(json.dumps(build(args.output),indent=2))
