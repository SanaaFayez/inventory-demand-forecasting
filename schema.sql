PRAGMA foreign_keys = ON;
CREATE TABLE product (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_cost_cents INTEGER NOT NULL CHECK(unit_cost_cents >= 0),
    pack_size INTEGER NOT NULL CHECK(pack_size > 0),
    safety_stock INTEGER NOT NULL CHECK(safety_stock >= 0)
);
CREATE TABLE sales (
    sku TEXT NOT NULL REFERENCES product(sku),
    week INTEGER NOT NULL CHECK(week >= 0),
    week_start TEXT NOT NULL,
    units INTEGER NOT NULL CHECK(units >= 0),
    promo INTEGER NOT NULL CHECK(promo IN (0,1)),
    PRIMARY KEY(sku,week)
);
CREATE TABLE inventory (
    sku TEXT PRIMARY KEY REFERENCES product(sku),
    as_of TEXT NOT NULL,
    on_hand INTEGER NOT NULL CHECK(on_hand >= 0),
    incoming INTEGER NOT NULL CHECK(incoming >= 0)
);
CREATE TABLE plan (
    sku TEXT PRIMARY KEY REFERENCES product(sku),
    week INTEGER NOT NULL,
    week_start TEXT NOT NULL,
    promo INTEGER NOT NULL CHECK(promo IN (0,1))
);
CREATE INDEX sales_week_idx ON sales(week,sku);
