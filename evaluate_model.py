"""Re-evaluate the saved local demo model on the chronological holdout."""
from pathlib import Path
import argparse
import hashlib
import json
import joblib
from database import BASE,sales_frame
from forecasting import make_features,split_features,forecast_units,last_week_forecast
from build_demo import evaluate

def evaluate_saved(artifacts=BASE/"artifacts"):
    artifacts=Path(artifacts)
    report=json.loads((artifacts/"metrics.json").read_text(encoding="utf-8"))
    model_path=artifacts/"model.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=report["model_sha256"]:
        raise ValueError("Model hash mismatch; rebuild using build_demo.py")
    model=joblib.load(model_path)
    _,_,test=split_features(make_features(sales_frame(artifacts/"inventory.sqlite")))
    return {"selected_model":report["selected_model"],"test_rows":len(test),
            "holdout":evaluate(test.units,forecast_units(model,test)),
            "holdout_baseline":evaluate(test.units,last_week_forecast(test))}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=BASE/"artifacts")
    args=p.parse_args()
    print(json.dumps(evaluate_saved(args.artifacts),indent=2))
