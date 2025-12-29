# app/data.py
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "online_retail_II.csv"

def load_data():
    df = pd.read_csv(DATA_PATH)

    # 1. Missing values
    df["Description"] = df["Description"].fillna("Tidak ada deskripsi")
    df = df.dropna(subset=["Customer ID"])
    df["Customer ID"] = df["Customer ID"].astype(str)

    # 2. Drop duplicates
    df = df.drop_duplicates()

    # 3. Convert date
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # 4. Positive only
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]

    # 5. IQR Quantity (MATCH STREAMLIT)
    Q1 = df["Quantity"].quantile(0.25)
    Q3 = df["Quantity"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["Quantity"] >= Q1 - 1.5 * IQR) &
            (df["Quantity"] <= Q3 + 1.5 * IQR)]

    return df


def data_overview(df, head_n: int = 5):
    head_n = max(1, min(int(head_n), 10))

    # --- hitung metrik bisnis ---
    # Revenue per row
    revenue = (df["Quantity"] * df["Price"]).sum()

    total_transactions = int(df.shape[0])
    total_customers = int(df["Customer ID"].nunique())

    # Total invoice (lebih meaningful daripada jumlah baris)
    total_invoices = int(df["InvoiceNo"].nunique()) if "InvoiceNo" in df.columns else None

    # AOV: Average Order Value (rata-rata nilai per invoice)
    if total_invoices and total_invoices > 0:
        invoice_value = (df.groupby("InvoiceNo")[["Quantity", "Price"]]
                           .apply(lambda x: (x["Quantity"] * x["Price"]).sum()))
        aov = float(invoice_value.mean())
    else:
        aov = None

    # Repeat customer rate: % customer yang beli >1 invoice
    if total_invoices and "Customer ID" in df.columns:
        inv_per_cust = df.groupby("Customer ID")["InvoiceNo"].nunique()
        repeat_rate = float((inv_per_cust > 1).mean())  # 0-1
    else:
        repeat_rate = None

    # Active customers last 30 days (dari tanggal terakhir di data)
    last_date = df["InvoiceDate"].max()
    cutoff_30d = last_date - pd.Timedelta(days=30)
    active_customers_30d = int(df.loc[df["InvoiceDate"] >= cutoff_30d, "Customer ID"].nunique())

    # Trend bulanan (3 bulan terakhir) untuk "sense of momentum"
    df_tmp = df.copy()
    df_tmp["revenue"] = df_tmp["Quantity"] * df_tmp["Price"]
    monthly = (df_tmp
               .set_index("InvoiceDate")
               .resample("MS")["revenue"]
               .sum()
               .tail(3))
    monthly_revenue = [{"month": idx.strftime("%Y-%m"), "revenue": float(val)} for idx, val in monthly.items()]

    # Top products by revenue (pakai Description kalau ada, fallback StockCode)
    if "Description" in df.columns:
        prod_key = "Description"
    elif "StockCode" in df.columns:
        prod_key = "StockCode"
    else:
        prod_key = None

    top_products = []
    if prod_key:
        top_p = (df_tmp.groupby(prod_key)["revenue"].sum().sort_values(ascending=False).head(5))
        top_products = [{"product": str(k), "revenue": float(v)} for k, v in top_p.items()]

    # --- output stakeholder-friendly ---
    return {
        "period": {
            "start": str(df["InvoiceDate"].min().date()),
            "end": str(df["InvoiceDate"].max().date()),
        },
        "snapshot": {
            "total_revenue": float(revenue),
            "total_invoices": total_invoices,
            "total_customers": total_customers,
            "total_line_items": total_transactions,  # baris transaksi
            "aov": aov,
            "repeat_customer_rate": repeat_rate,     # 0-1
            "active_customers_30d": active_customers_30d,
        },
        "trend": {
            "monthly_revenue_last_3": monthly_revenue
        },
        "top_insights": {
            "top_products_by_revenue": top_products
        },
        "sample_rows": df.head(head_n).to_dict(orient="records"),
    }

