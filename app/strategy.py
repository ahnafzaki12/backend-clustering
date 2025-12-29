def cluster_strategy():
    return {
        0: {
            "persona": "High Value & At Risk",
            "reason": "Nilai belanja tinggi tetapi sudah lama tidak transaksi",
            "strategy": [
                "VIP loyalty program",
                "Win-back campaign",
                "Personalized offers"
            ]
        },
        1: {
            "persona": "At Risk",
            "reason": "Frekuensi dan nilai belanja rendah",
            "strategy": [
                "Mass reactivation promo",
                "Email marketing",
                "Discount bundling"
            ]
        },
        2: {
            "persona": "Growing Customers",
            "reason": "Pelanggan baru dengan potensi meningkat",
            "strategy": [
                "Onboarding campaign",
                "Product education",
                "Upselling"
            ]
        }
    }
    
def assign_segment(rfm):
    rec_med = rfm["Recency"].median()
    freq_med = rfm["Frequency"].median()
    mon_med = rfm["Monetary"].median()

    def segment(row):
        if row['Frequency'] > freq_med and row['Monetary'] > mon_med and row['Recency'] <= rec_med:
            return 'Champions'
        elif row['Frequency'] > freq_med and row['Recency'] <= rec_med:
            return 'Loyalists'
        elif row['Frequency'] <= freq_med and row['Monetary'] > mon_med:
            return 'Big spenders, low frequency'
        elif row['Recency'] <= rec_med and row['Frequency'] <= freq_med and row['Monetary'] <= mon_med:
            return 'New but promising'
        elif row['Recency'] > rec_med:
            return 'At-risk'
        else:
            return 'Low-value, low-engagement'

    rfm["Segment"] = rfm.apply(segment, axis=1)
    return rfm
