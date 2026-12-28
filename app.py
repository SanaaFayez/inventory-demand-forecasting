"""Local read-only synthetic stock planning dashboard and JSON API."""
from pathlib import Path
from contextlib import closing
import hashlib
import json
import joblib
from flask import Flask, jsonify, render_template, request, abort
from database import BASE, open_readonly
from forecasting import forecast_inventory

def create_app(artifacts=BASE/"artifacts"):
    artifacts=Path(artifacts)
    app=Flask(__name__)
    report=json.loads((artifacts/"metrics.json").read_text(encoding="utf-8"))
    model_file=artifacts/"model.joblib"
    if hashlib.sha256(model_file.read_bytes()).hexdigest()!=report["model_sha256"]:
        raise ValueError("Model artifact checksum does not match the local report. Run build_demo.py.")
    model=joblib.load(model_file)  # Load only this project's locally generated artifact.
    db=artifacts/"inventory.sqlite"
    rows=forecast_inventory(model,db)
    by_sku={r["sku"]:r for r in rows}
    def require_sku(sku):
        if sku not in by_sku: abort(404,description="Unknown SKU")
        return by_sku[sku]
    def history(sku,limit=12):
        require_sku(sku)
        with closing(open_readonly(db)) as con:
            data=con.execute("SELECT week_start,units,promo FROM sales WHERE sku=? ORDER BY week DESC LIMIT ?",(sku,limit)).fetchall()
            return [dict(r) for r in reversed(data)]
    @app.errorhandler(404)
    def not_found(exc):
        if request.path.startswith("/api/"):
            return jsonify(error="Not found",message=exc.description),404
        return "Product or page not found",404
    @app.get("/")
    def dashboard():
        sku=request.args.get("sku",rows[0]["sku"])
        selected=require_sku(sku)
        hist=history(sku)
        max_units=max([x["units"] for x in hist]+[selected["demand_forecast_units"],1])
        return render_template("dashboard.html",rows=rows,selected=selected,hist=hist,max_units=max_units,
                               report=report,low=sum(r["suggested_replenishment_units"]>0 for r in rows),
                               forecast_total=sum(r["demand_forecast_units"] for r in rows),
                               reorder_total=sum(r["suggested_replenishment_units"] for r in rows))
    @app.get("/api/health")
    def health():
        return jsonify(status="ok",data_type="synthetic demo")
    @app.get("/api/products")
    def products():
        return jsonify(data_type="synthetic demo",products=[{k:r[k] for k in ("sku","product","category","pack_size")} for r in rows])
    @app.get("/api/inventory")
    def inventory():
        return jsonify(data_type="synthetic demo",inventory=rows)
    @app.get("/api/forecast/<sku>")
    def forecast(sku):
        return jsonify(require_sku(sku))
    @app.get("/api/history/<sku>")
    def api_history(sku):
        try: weeks=int(request.args.get("weeks","12"))
        except ValueError: return jsonify(error="weeks must be an integer from 1 to 52"),400
        if not 1<=weeks<=52: return jsonify(error="weeks must be an integer from 1 to 52"),400
        return jsonify(sku=sku,data_type="synthetic demo",history=history(sku,weeks))
    @app.get("/api/metrics")
    def metrics():
        return jsonify(report)
    @app.after_request
    def add_headers(response):
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Cache-Control"]="no-store"
        return response
    return app

if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=8002,debug=False)
