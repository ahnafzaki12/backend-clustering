# app/rfm.py
from app.clustering import predict_cluster
from app.strategy import assign_segment

def remove_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    return df[(df[col] >= Q1 - 1.5 * IQR) &
              (df[col] <= Q3 + 1.5 * IQR)]

def calculate_rfm(df):
    df = df.copy()

    latest = df["InvoiceDate"].max()
    df["Recency"] = (latest - df["InvoiceDate"]).dt.days

    frequency = (
        df.groupby("Customer ID")["InvoiceDate"]
        .nunique()
        .reset_index(name="Frequency")
    )

    monetary = (
    df.groupby("Customer ID")["Price"]
    .sum()
    .reset_index(name="Monetary")
    )


    recency = df[["Customer ID", "Recency"]].drop_duplicates()

    rfm = (
        frequency
        .merge(monetary, on="Customer ID")
        .merge(recency, on="Customer ID")
    )

    # Outlier removal (MATCH STREAMLIT)
    rfm = remove_iqr(rfm, "Recency")
    rfm = remove_iqr(rfm, "Frequency")
    rfm = remove_iqr(rfm, "Monetary")

    return rfm

def rfm_summary(rfm):
    return {
        "recency": {
            "min": int(rfm["Recency"].min()),
            "mean": float(rfm["Recency"].mean()),
            "max": int(rfm["Recency"].max())
        },
        "frequency": {
            "min": int(rfm["Frequency"].min()),
            "mean": float(rfm["Frequency"].mean()),
            "max": int(rfm["Frequency"].max())
        },
        "monetary": {
            "min": float(rfm["Monetary"].min()),
            "mean": float(rfm["Monetary"].mean()),
            "max": float(rfm["Monetary"].max())
        }
    }

def build_rfm_cluster(df, model, scaler):

    rfm = calculate_rfm(df)
    rfm = assign_segment(rfm)
    rfm = predict_cluster(rfm, model, scaler)
    return rfm