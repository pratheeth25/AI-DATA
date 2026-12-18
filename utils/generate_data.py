import json
from pathlib import Path
import numpy as np
import pandas as pd
from faker import Faker


def generate():
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    fake = Faker("en_IN")
    fake.seed_instance(42)
    customers = pd.DataFrame({"customer_id": [f"C{i:05}" for i in range(2000)],
                              "name": [fake.name() for _ in range(2000)]})
    customers.to_csv(out / "customers.csv", index=False)
    n = 10000
    product = rng.integers(0, 300, n)
    price = rng.uniform(80, 1500, 300).round(2)[product]
    weight = rng.uniform(.2, 9, 300).round(2)[product]
    qty = rng.integers(1, 11, n)
    order = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 330, n), unit="D")
    ship = order + pd.to_timedelta(rng.integers(1, 4, n), unit="D")
    days = rng.integers(1, 9, n)
    delivery = ship + pd.to_timedelta(days, unit="D")
    df = pd.DataFrame(dict(
        order_id=[f"O{i:05}" for i in range(n)], customer_id=rng.choice(customers.customer_id, n),
        product_id=np.char.add("P", product.astype(str)),
        product_category=np.array(["Home","Apparel","Tools","Office","Electronics"])[product % 5],
        supplier_name=np.array([fake.company() for _ in range(20)])[product % 20],
        warehouse_location=rng.choice(["Pune","Bengaluru","Chennai","Delhi"], n),
        quantity=qty.astype(object), unit_price=price, total_amount=(qty*price).round(2),
        product_weight=weight, shipping_cost=(50+weight*qty*3).round(2),
        order_date=order.strftime("%Y-%m-%d"), shipment_date=ship.strftime("%Y-%m-%d"),
        delivery_date=delivery.strftime("%Y-%m-%d"), delivery_status=np.where(days>6,"Late","Delivered"),
        shipping_method=np.where(days<4,"Express","Standard"), delivery_duration=days,
        customer_rating=rng.integers(1,6,n)))
    truth = {}
    pool = iter(rng.permutation(n).tolist())

    def inject(kind, count, col, value):
        rows = [next(pool) for _ in range(count)]
        truth[kind] = rows
        df.loc[rows, col] = value(rows) if callable(value) else value

    inject("missing", 320, "customer_rating", np.nan)
    inject("negative", 100, "quantity", lambda r: -qty[r])
    inject("foreign key", 85, "customer_id", "UNKNOWN")
    inject("date format", 140, "order_date", lambda r: order[r].strftime("%Y/%m/%d"))
    inject("category", 160, "product_category", lambda r: df.loc[r,"product_category"].str.lower()+" ")
    inject("type", 70, "quantity", "five")
    inject("IQR", 80, "shipping_cost", 5000)
    inject("Isolation Forest", 80, ["quantity","product_weight","shipping_cost"], [10,8.95,51])
    rows = truth["Isolation Forest"]
    df.loc[rows,"total_amount"] = (10*price[rows]).round(2)
    inject("total", 120, "total_amount", lambda r: qty[r]*price[r]+100)
    inject("chronology", 90, "shipment_date", lambda r: (order[r]-np.timedelta64(1,"D")).strftime("%Y-%m-%d"))
    targets = sorted(next(pool) for _ in range(200))
    truth["duplicate"] = targets[100:]
    df.iloc[targets[100:]] = df.iloc[targets[:100]].to_numpy()
    df.to_csv(out / "orders.csv", index=False)
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))


if __name__ == "__main__":
    generate()

