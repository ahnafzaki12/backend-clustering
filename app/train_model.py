import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from app.data import load_data
from app.rfm import calculate_rfm

df = load_data()
rfm = calculate_rfm(df)

scaler = StandardScaler()
scaled = scaler.fit_transform(rfm[["Recency","Frequency","Monetary"]])

kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=42
)
kmeans.fit(scaled)

joblib.dump(kmeans, "model/kmeans_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
