def predict_cluster(rfm, model, scaler):
    scaled = scaler.transform(
        rfm[["Recency", "Frequency", "Monetary"]]
    )

    rfm["Cluster"] = model.predict(scaled)
    return rfm


def cluster_profile(rfm):
    profile = (
        rfm.groupby("Cluster")
        .agg(
            total_customers=("Customer ID", "count"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean")
        )
        .round(2)
        .reset_index()
    )

    return profile.to_dict(orient="records")
