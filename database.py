"""SQLite schema and deterministic fictional business records."""
from pathlib import Path
import sqlite3
from contextlib import closing
from datetime import date, timedelta
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
START = date(2024, 1, 1)
WEEKS = 156
SEED = 42
PRODUCTS = [
    ("PKG-001","Shipping Cartons","Packaging",225,10,35,95),
    ("PKG-002","Padded Mailers","Packaging",85,25,45,150),
    ("PKG-003","Packing Tape","Packaging",165,12,28,74),
    ("PKG-004","Stretch Wrap","Packaging",545,6,18,47),
    ("WHS-001","Storage Bins","Warehouse",850,4,12,30),
    ("WHS-002","Shelf Labels","Warehouse",45,50,80,185),
    ("WHS-003","Pallet Collars","Warehouse",2200,2,7,24),
    ("WHS-004","Safety Gloves","Warehouse",330,10,28,81),
    ("DLV-001","Delivery Pouches","Delivery",235,10,30,88),
    ("DLV-002","Document Sleeves","Delivery",65,25,40,130),
    ("DLV-003","Cargo Straps","Delivery",1190,5,12,37),
    ("DLV-004","Thermal Labels","Delivery",410,10,22,70),
]

def open_readonly(db):
    conn=sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True)
    conn.row_factory=sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def create_database(path):
    path=Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    with closing(sqlite3.connect(path)) as con:
        con.executescript((BASE/"schema.sql").read_text(encoding="utf-8"))
        for i,(sku,name,category,cost,pack,safety,base) in enumerate(PRODUCTS):
            con.execute("INSERT INTO product VALUES(?,?,?,?,?,?)",(sku,name,category,cost,pack,safety))
            promos=rng.random(WEEKS+1)<0.17
            for t in range(WEEKS):
                phase=2*np.pi*(t%52)/52
                annual=1+0.20*np.sin(phase+i/7)+0.09*np.cos(phase*2)
                trend=1+t*0.0015
                demand=max(1,base*annual*trend*(1+0.36*promos[t])+rng.normal(0,max(2,base*0.07)))
                units=max(0,int(round(demand)))
                con.execute("INSERT INTO sales VALUES(?,?,?,?,?)",(sku,t,(START+timedelta(weeks=t)).isoformat(),units,int(promos[t])))
            as_of=(START+timedelta(weeks=WEEKS-1,days=6)).isoformat()
            con.execute("INSERT INTO inventory VALUES(?,?,?,?)",(sku,as_of,int(round(base*rng.uniform(.15,1.6))),int(round(base*rng.uniform(0,.45)))))
            con.execute("INSERT INTO plan VALUES(?,?,?,?)",(sku,WEEKS,(START+timedelta(weeks=WEEKS)).isoformat(),int(promos[-1])))
        con.commit()
    return path

def sales_frame(path):
    with closing(open_readonly(path)) as con:
        return pd.read_sql_query("SELECT s.sku,s.week,s.week_start,s.units,s.promo,p.category FROM sales s JOIN product p USING(sku) ORDER BY s.sku,s.week",con)

def inventory_frame(path):
    with closing(open_readonly(path)) as con:
        return pd.read_sql_query("SELECT p.*,i.as_of,i.on_hand,i.incoming,n.week,n.week_start,n.promo FROM product p JOIN inventory i USING(sku) JOIN plan n USING(sku) ORDER BY p.sku",con)
