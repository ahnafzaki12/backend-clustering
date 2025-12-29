from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Security
import joblib
from fastapi.middleware.cors import CORSMiddleware
from core.security import verify_api_key
import os

from app.data import load_data, data_overview
from app.rfm import calculate_rfm, rfm_summary, build_rfm_cluster
from app.clustering import cluster_profile
from app.strategy import cluster_strategy, assign_segment

app = FastAPI(title="Customer Segmentation API")

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)

@app.on_event("startup")
def startup_event():
    global df, kmeans_model, scaler
    df = load_data()
    kmeans_model = joblib.load("model/kmeans_model.pkl")
    scaler = joblib.load("model/scaler.pkl")

@app.get("/")
def root():
    return {"status": "API is running"}

@app.get("/data/overview")
def dataset_overview():
    return data_overview(df)

@app.get("/data/metadata")
def data_metadata():
    df_tmp = df.copy()
    df_tmp["Revenue"] = df_tmp["Quantity"] * df_tmp["Price"]

    top_countries = (
        df_tmp
        .groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .round(2)
    )

    return {
        "total_columns": int(df.shape[1]),
        "columns": [
            {
                "name": col,
                "dtype": str(df[col].dtype)
            } for col in df.columns
        ],
        "date_range": {
            "start": str(df["InvoiceDate"].min().date()),
            "end": str(df["InvoiceDate"].max().date())
        },
        "countries": sorted(df["Country"].dropna().unique().tolist()),
        "total_countries": int(df["Country"].nunique()),
        "top_countries": [
            {
                "country": country,
                "revenue": float(revenue)
            }
            for country, revenue in top_countries.items()
        ]
    }

@app.get("/eda/rfm")
def eda_rfm():
    rfm = calculate_rfm(df)
    return rfm_summary(rfm)

@app.get("/eda/transactions")
def eda_transactions():
    import numpy as np
    import pandas as pd

    df_tmp = df.copy()

    quantity_dist = (
        df_tmp["Quantity"]
        .clip(upper=df_tmp["Quantity"].quantile(0.95))
        .value_counts()
        .sort_index()
    )

    price_dist = (
        df_tmp["Price"]
        .clip(upper=df_tmp["Price"].quantile(0.95))
        .round(2)
        .value_counts()
        .sort_index()
    )

    tx_per_day = (
        df_tmp
        .set_index("InvoiceDate")
        .resample("D")
        .size()
    )

    top_products = (
        df_tmp
        .assign(revenue=df_tmp["Quantity"] * df_tmp["Price"])
        .groupby("Description")["revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    df_tmp["hour"] = df_tmp["InvoiceDate"].dt.hour
    tx_per_hour = df_tmp.groupby("hour").size()

    tx_per_month = (
        df_tmp
        .set_index("InvoiceDate")
        .resample("MS")
        .size()
    )

    return {
        "quantity_distribution": [
            {"quantity": int(k), "count": int(v)}
            for k, v in quantity_dist.items()
        ],
        "price_distribution": [
            {"price": float(k), "count": int(v)}
            for k, v in price_dist.items()
        ],
        "transactions_per_day": [
            {"date": str(k.date()), "count": int(v)}
            for k, v in tx_per_day.items()
        ],
        "top_products": [
            {"product": str(k), "revenue": float(v)}
            for k, v in top_products.items()
        ],
        "transactions_per_hour": [
            {"hour": int(k), "count": int(v)}
            for k, v in tx_per_hour.items()
        ],
        "transactions_per_month": [
            {"month": k.strftime("%Y-%m"), "count": int(v)}
            for k, v in tx_per_month.items()
        ]
    }

@app.get("/cluster/profile")
def cluster_profiles():
    rfm = build_rfm_cluster(df, kmeans_model, scaler)
    return cluster_profile(rfm)

@app.get("/cluster/insight")
def cluster_insight():
    rfm = build_rfm_cluster(df, kmeans_model, scaler)

    summary = (
        rfm.groupby(["Cluster", "Segment"])
        .size()
        .reset_index(name="total_customers")
    )
    return summary.to_dict(orient="records")

@app.get("/business/revenue-by-cluster", dependencies=[Security(verify_api_key)])
def revenue_by_cluster():
    rfm = build_rfm_cluster(df, kmeans_model, scaler)

    return (
        rfm.groupby("Cluster")["Monetary"]
        .sum()
        .round(2)
        .to_dict()
    )

@app.get("/business/summary", dependencies=[Security(verify_api_key)])
def business_summary():
    rfm = build_rfm_cluster(df, kmeans_model, scaler)

    return {
        "total_customers": int(rfm.shape[0]),
        "champions_pct": round((rfm["Segment"] == "Champions").mean() * 100, 2),
        "at_risk_pct": round((rfm["Segment"] == "At-risk").mean() * 100, 2),
        "high_value_clusters": rfm.groupby("Cluster")["Monetary"].mean().to_dict()
    }
    
@app.get("/cluster/strategy")
def get_cluster_strategy():
    return cluster_strategy()

@app.get("/predict/customer")
def predict_customer(recency: int, frequency: int, monetary: float):
    import pandas as pd

    data = pd.DataFrame([[recency, frequency, monetary]],
                        columns=["Recency", "Frequency", "Monetary"])

    scaled = scaler.transform(data)
    cluster = int(kmeans_model.predict(scaled)[0])

    return {
        "cluster": cluster,
        "strategy": cluster_strategy()[cluster]
    }

@app.get("/executive/summary", dependencies=[Security(verify_api_key)])
def executive_summary():
    rfm = build_rfm_cluster(df, kmeans_model, scaler)

    total_revenue = float(rfm["Monetary"].sum())

    top_cluster = (
        rfm.groupby("Cluster")["Monetary"]
        .sum()
        .idxmax()
    )

    at_risk_pct = round((rfm["Segment"] == "At-risk").mean() * 100, 2)

    return {
        "total_revenue": round(total_revenue, 2),
        "top_revenue_cluster": int(top_cluster),
        "at_risk_customers_pct": at_risk_pct,
        "recommended_action": cluster_strategy()[top_cluster]
    }

@app.get("/risk/churn", dependencies=[Security(verify_api_key)])
def churn_risk():
    rfm = calculate_rfm(df)
    rfm = assign_segment(rfm)

    risk = rfm[
        (rfm["Segment"] == "At-risk") &
        (rfm["Frequency"] <= rfm["Frequency"].median())
    ]

    return {
        "total_at_risk": int(risk.shape[0]),
        "sample_customers": risk.head(10).to_dict(orient="records")
    }

@app.get("/business/revenue-leakage", dependencies=[Security(verify_api_key)])
def revenue_leakage():
    rfm = calculate_rfm(df)
    rfm = assign_segment(rfm)

    at_risk = rfm[rfm["Segment"] == "At-risk"]

    return {
        "lost_customers": int(at_risk.shape[0]),
        "potential_revenue": round(at_risk["Monetary"].sum(), 2),
        "note": "Estimasi revenue yang berisiko hilang jika tidak ada tindakan"
    }

@app.get("/marketing/target", dependencies=[Security(verify_api_key)])
def marketing_target(segment: str):
    rfm = calculate_rfm(df)
    rfm = assign_segment(rfm)

    target = rfm[rfm["Segment"] == segment]

    return {
        "segment": segment,
        "total_customers": int(target.shape[0]),
        "customers": target.head(20).to_dict(orient="records")
    }
    
@app.get("/marketing/targets", dependencies=[Security(verify_api_key)])
def marketing_targets():
    rfm = calculate_rfm(df)
    rfm = assign_segment(rfm)

    result = {}

    for seg in rfm["Segment"].unique():
        data = rfm[rfm["Segment"] == seg]

        result[seg] = {
            "total_customers": int(data.shape[0]),
            "sample_customers": data.head(20).to_dict(orient="records")
        }

    return result

@app.get("/risk/churn-warning", dependencies=[Security(verify_api_key)])
def get_churn_warning():
    rfm = calculate_rfm(df)
    
    threshold = rfm["Recency"].mean() + (2 * rfm["Recency"].std())
    
    churn_candidates = rfm[rfm["Recency"] > threshold].sort_values("Monetary", ascending=False)
    
    return {
        "churn_threshold_days": round(threshold, 0),
        "at_risk_count": int(churn_candidates.shape[0]),
        "at_risk_revenue_loss": round(churn_candidates["Monetary"].sum(), 2),
        "high_priority_to_save": churn_candidates.head(10).to_dict(orient="records"),
        "suggestion": "Kirimkan voucher 'We Miss You' atau diskon khusus untuk daftar pelanggan ini segera."
    }

