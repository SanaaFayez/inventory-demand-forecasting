"""Temporal features, prediction and illustrative replenishment suggestions."""
import math
import numpy as np
import pandas as pd
from database import sales_frame, inventory_frame

FEATURES=["sku","category","week","promo","season_sin","season_cos","lag1","lag2","lag4","rolling4"]
NUMERIC=FEATURES[2:]
CATEGORICAL=FEATURES[:2]
VALID_START=124
TEST_START=140

def make_features(sales):
    frame=sales.sort_values(["sku","week"]).copy()
    g=frame.groupby("sku",sort=False)["units"]
    for lag in (1,2,4):
        frame[f"lag{lag}"]=g.shift(lag)
    frame["rolling4"]=g.transform(lambda x:x.shift(1).rolling(4).mean())
    frame["season_sin"]=np.sin(2*np.pi*frame["week"]/52)
    frame["season_cos"]=np.cos(2*np.pi*frame["week"]/52)
    return frame.dropna(subset=["lag1","lag2","lag4","rolling4"]).reset_index(drop=True)

def split_features(frame):
    return (frame[frame.week<VALID_START].copy(),
            frame[(frame.week>=VALID_START)&(frame.week<TEST_START)].copy(),
            frame[frame.week>=TEST_START].copy())

def last_week_forecast(frame):
    return np.maximum(0,frame["lag1"].to_numpy(dtype=float))

def forecast_units(model,frame):
    return np.maximum(0,model.predict(frame[FEATURES]))

def next_features(db):
    past=sales_frame(db)
    plan=inventory_frame(db)
    plan_cols=plan[["sku","week","week_start","promo","category"]].copy()
    plan_cols["units"]=np.nan
    frame=make_features(pd.concat([past,plan_cols],ignore_index=True))
    out=frame[frame["week"]==int(plan["week"].iloc[0])].copy()
    if len(out)!=len(plan) or out["sku"].nunique()!=len(plan):
        raise ValueError("Incomplete demand history")
    return out

def restock(forecast,on_hand,incoming,safety,pack):
    if not math.isfinite(forecast) or forecast<0 or min(on_hand,incoming,safety)<0 or pack<1:
        raise ValueError("Invalid inventory inputs")
    projected=max(0,int(math.ceil(forecast)))
    threshold=projected+safety
    shortage=max(0,threshold-on_hand-incoming)
    order=math.ceil(shortage/pack)*pack
    return projected,threshold,order

def forecast_inventory(model,db):
    plan=inventory_frame(db)
    features=next_features(db)
    preds=forecast_units(model,features)
    records=[]
    for sku,forecast in zip(features["sku"],preds):
        row=plan[plan.sku==sku].iloc[0]
        q,threshold,order=restock(float(forecast),int(row.on_hand),int(row.incoming),int(row.safety_stock),int(row.pack_size))
        records.append({
            "sku":sku,"product":row["name"],"category":row.category,"as_of":row.as_of,"forecast_week":row.week_start,
            "planned_promotion":bool(row.promo),"demand_forecast_units":q,"on_hand_units":int(row.on_hand),
            "incoming_units":int(row.incoming),"safety_stock_units":int(row.safety_stock),"pack_size":int(row.pack_size),
            "target_stock_units":threshold,"suggested_replenishment_units":order,
            "status":"Replenish" if order>0 else "Sufficient",
            "estimated_replenishment_cost":round(order*int(row.unit_cost_cents)/100,2),
            "currency":"USD","data_type":"synthetic demo"
        })
    return records
