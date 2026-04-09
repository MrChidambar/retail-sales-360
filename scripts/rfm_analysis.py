"""
rfm_analysis.py — Phase 4: RFM Segmentation Script
Project: Retail Sales 360
Input  : data/online_retail_clean.csv
Output : data/rfm_scored.csv, data/customer_segments.csv

Usage:
    python scripts/rfm_analysis.py
    python scripts/rfm_analysis.py --input data/online_retail_clean.csv --k 4
"""

import pandas as pd
import numpy as np
import argparse
import os
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_INPUT    = '../data/online_retail_clean.csv'
DEFAULT_RFM_OUT  = '../data/rfm_scored.csv'
DEFAULT_SEG_OUT  = '../data/customer_segments.csv'
DEFAULT_K        = 4

SEGMENT_LABELS = {
    0: 'Champions',
    1: 'Loyal Customers',
    2: 'At Risk',
    3: 'Lost Customers',
}

SEGMENT_ACTIONS = {
    'Champions'      : 'Reward & retain — VIP programme, early access, referral asks',
    'Loyal Customers': 'Upsell — bundle deals, cross-sell, tiered loyalty rewards',
    'At Risk'        : 'Win-back — "We miss you" email, time-limited discount',
    'Lost Customers' : 'Re-engage or accept churn — final big-discount campaign',
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def log(msg, indent=0):
    print('  ' * indent + msg)

def section(title):
    print(f"\n{'─'*52}\n  {title}\n{'─'*52}")


# ── RFM Pipeline ──────────────────────────────────────────────────────────────
def run_rfm(input_path: str, k: int, rfm_out: str, seg_out: str) -> pd.DataFrame:

    # 1. Load
    section("Step 1 — Load data")
    if not os.path.exists(input_path):
        print(f"ERROR: File not found → {input_path}")
        sys.exit(1)
    df = pd.read_csv(input_path, parse_dates=['InvoiceDate'])
    log(f"Loaded   : {input_path}")
    log(f"Shape    : {df.shape[0]:,} rows × {df.shape[1]} cols")
    log(f"Customers: {df['CustomerID'].nunique():,}")

    # 2. Calculate RFM
    section("Step 2 — Calculate RFM values")
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    log(f"Snapshot date: {snapshot_date.date()}")

    rfm = df.groupby('CustomerID').agg(
        Recency   = ('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
        Frequency = ('InvoiceNo',   'nunique'),
        Monetary  = ('TotalPrice',  'sum')
    ).reset_index()
    rfm['Monetary'] = rfm['Monetary'].round(2)

    log(f"\nRFM table: {rfm.shape[0]:,} customers")
    log(f"Recency   — min: {rfm['Recency'].min()}d  max: {rfm['Recency'].max()}d  mean: {rfm['Recency'].mean():.0f}d")
    log(f"Frequency — min: {rfm['Frequency'].min()}  max: {rfm['Frequency'].max()}  mean: {rfm['Frequency'].mean():.1f}")
    log(f"Monetary  — min: £{rfm['Monetary'].min():.2f}  max: £{rfm['Monetary'].max():,.2f}  mean: £{rfm['Monetary'].mean():,.2f}")

    # 3. Score 1–5
    section("Step 3 — Score dimensions 1–5 (quintiles)")
    rfm['R_Score'] = pd.qcut(rfm['Recency'], q=5, labels=[5,4,3,2,1]).astype(int)
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5]).astype(int)
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'),  q=5, labels=[1,2,3,4,5]).astype(int)
    rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
    rfm['RFM_Total'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']
    log("R_Score, F_Score, M_Score, RFM_Score, RFM_Total added")

    # 4. Scale
    section("Step 4 — Normalise with StandardScaler")
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['Recency','Frequency','Monetary']])
    log("Scaled Recency, Frequency, Monetary to mean=0, std=1")

    # 5. Find optimal K
    section(f"Step 5 — Silhouette check around K={k}")
    k_range = range(max(2, k-2), min(11, k+3))
    best_sil, best_k = -1, k
    for ki in k_range:
        km = KMeans(n_clusters=ki, random_state=42, n_init=10)
        km.fit(rfm_scaled)
        sil = silhouette_score(rfm_scaled, km.labels_)
        marker = " ← chosen" if ki == k else (f" ← best sil" if sil > best_sil else "")
        log(f"K={ki}  Inertia: {km.inertia_:>10,.0f}  Silhouette: {sil:.4f}{marker}")
        if sil > best_sil:
            best_sil, best_k = sil, ki

    # 6. Apply KMeans
    section(f"Step 6 — Apply K-Means (K={k})")
    km_final = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm['Cluster'] = km_final.fit_predict(rfm_scaled)
    log(f"K={k} applied. Inertia: {km_final.inertia_:,.0f}")
    log(f"Customers per cluster:")
    for c, n in rfm['Cluster'].value_counts().sort_index().items():
        log(f"  Cluster {c}: {n:,}", indent=1)

    # 7. Label segments
    section("Step 7 — Label segments")
    cluster_rfm_rank = (
        rfm.groupby('Cluster')['RFM_Total'].mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    label_list = ['Champions','Loyal Customers','At Risk','Lost Customers']
    seg_map = {cluster: label_list[i] for i, cluster in enumerate(cluster_rfm_rank[:k])}
    rfm['Segment'] = rfm['Cluster'].map(seg_map)
    log("Segment labels assigned:")
    for cluster, label in seg_map.items():
        n   = (rfm['Segment'] == label).sum()
        pct = n / len(rfm) * 100
        log(f"  Cluster {cluster} → {label:<20} {n:,} ({pct:.1f}%)", indent=1)

    # 8. Summary
    section("Step 8 — Segment summary")
    seg_summary = rfm.groupby('Segment').agg(
        Customers    = ('CustomerID', 'count'),
        Avg_Recency  = ('Recency',    'mean'),
        Avg_Frequency= ('Frequency',  'mean'),
        Avg_Monetary = ('Monetary',   'mean'),
        Total_Revenue= ('Monetary',   'sum'),
    ).round(1).reset_index()
    seg_summary['Revenue_%'] = (seg_summary['Total_Revenue'] /
                                 seg_summary['Total_Revenue'].sum() * 100).round(1)
    seg_summary = seg_summary.sort_values('Total_Revenue', ascending=False)
    log("\n" + seg_summary.to_string(index=False))

    # 9. Action plan
    section("Step 9 — Action plan")
    for seg in ['Champions','Loyal Customers','At Risk','Lost Customers']:
        if seg in SEGMENT_ACTIONS:
            log(f"{seg}: {SEGMENT_ACTIONS[seg]}")

    # 10. Save
    section("Step 10 — Save outputs")
    os.makedirs(os.path.dirname(rfm_out),  exist_ok=True)
    os.makedirs(os.path.dirname(seg_out),  exist_ok=True)
    rfm.to_csv(rfm_out, index=False)
    log(f"Saved: {rfm_out}  ({len(rfm):,} rows)")
    seg_summary.to_csv(seg_out, index=False)
    log(f"Saved: {seg_out}  ({len(seg_summary)} segments)")

    return rfm


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run RFM segmentation on cleaned retail data.')
    parser.add_argument('--input',  default=DEFAULT_INPUT,   help='Path to clean CSV')
    parser.add_argument('--k',      default=DEFAULT_K, type=int, help='Number of clusters')
    parser.add_argument('--rfm_out',default=DEFAULT_RFM_OUT, help='Path for rfm_scored.csv')
    parser.add_argument('--seg_out',default=DEFAULT_SEG_OUT, help='Path for customer_segments.csv')
    args = parser.parse_args()

    print("\n" + "="*52)
    print("   RETAIL SALES 360 — RFM SEGMENTATION SCRIPT")
    print("="*52)

    rfm_df = run_rfm(args.input, args.k, args.rfm_out, args.seg_out)

    print("\n" + "="*52)
    print("   DONE — Segmentation complete")
    print("="*52 + "\n")
