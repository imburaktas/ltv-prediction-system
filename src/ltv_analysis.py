"""
Player Value & Marketing Intelligence System
============================================
LTV Prediction | Player Segmentation | UA & ROAS Optimization

Author: Burak
Date: January 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Plot settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

print("=" * 60)
print("PLAYER VALUE & MARKETING INTELLIGENCE SYSTEM")
print("=" * 60)

# =============================================================================
# 1. DATA LOADING
# =============================================================================
print("\n📊 BÖLÜM 1: VERİ YÜKLEME")
print("-" * 40)

ad_spend = pd.read_csv('../data/raw/ad_spend.csv')
user_source = pd.read_csv('../data/raw/user_source.csv')
purchases = pd.read_csv('../data/raw/purchases.tsv', sep='\t')

print(f"Ad Spend:    {ad_spend.shape[0]:,} satır, {ad_spend.shape[1]} kolon")
print(f"User Source: {user_source.shape[0]:,} satır, {user_source.shape[1]} kolon")
print(f"Purchases:   {purchases.shape[0]:,} satır, {purchases.shape[1]} kolon")

# =============================================================================
# 2. DATA PREPARATION
# =============================================================================
print("\n📊 BÖLÜM 2: VERİ HAZIRLAMA")
print("-" * 40)

# Convert dates
user_source['install_date'] = pd.to_datetime(user_source['install_date'])
purchases['date'] = pd.to_datetime(purchases['date'])
ad_spend['date'] = pd.to_datetime(ad_spend['date'])

# Rename 'type' to 'source' for clarity
user_source = user_source.rename(columns={'type': 'source'})

# Clean source names
user_source['source'] = user_source['source'].replace({
    'Tik Tok Ads': 'TikTok Ads',
    '': 'organic'
})
user_source['source'] = user_source['source'].fillna('organic')

# Calculate user LTV from purchases
user_ltv = purchases.groupby('user_id').agg({
    'value_in_USD': 'sum',
    'ltv': 'max',
    'transaction_id': 'count'
}).reset_index()
user_ltv.columns = ['user_id', 'total_spend', 'ltv', 'purchase_count']

# Merge with user source
user_data = user_source.merge(user_ltv, on='user_id', how='left')
user_data['total_spend'] = user_data['total_spend'].fillna(0)
user_data['ltv'] = user_data['ltv'].fillna(0)
user_data['purchase_count'] = user_data['purchase_count'].fillna(0)

# Is paying user flag
user_data['is_paying'] = (user_data['total_spend'] > 0).astype(int)

# Days since install (from last date in data)
max_date = user_data['install_date'].max()
user_data['days_since_install'] = (max_date - user_data['install_date']).dt.days

print(f"Toplam kullanıcı: {len(user_data):,}")
print(f"Ödeme yapan: {user_data['is_paying'].sum():,} ({user_data['is_paying'].mean()*100:.1f}%)")
print(f"Toplam gelir: ${user_data['total_spend'].sum():,.2f}")

# =============================================================================
# 3. EXPLORATORY DATA ANALYSIS
# =============================================================================
print("\n📊 BÖLÜM 3: KEŞİFSEL VERİ ANALİZİ")
print("-" * 40)

# Source distribution
print("\n🔹 Kaynak Dağılımı:")
source_stats = user_data.groupby('source').agg({
    'user_id': 'count',
    'is_paying': 'sum',
    'total_spend': 'sum',
    'ltv': 'mean'
}).reset_index()
source_stats.columns = ['source', 'users', 'paying_users', 'revenue', 'avg_ltv']
source_stats['conversion_rate'] = source_stats['paying_users'] / source_stats['users'] * 100
source_stats['arpu'] = source_stats['revenue'] / source_stats['users']
print(source_stats.to_string(index=False))

# Platform distribution
print("\n🔹 Platform Dağılımı:")
platform_stats = user_data.groupby('platform').agg({
    'user_id': 'count',
    'is_paying': 'sum',
    'total_spend': 'sum'
}).reset_index()
platform_stats.columns = ['platform', 'users', 'paying_users', 'revenue']
platform_stats['conversion_rate'] = platform_stats['paying_users'] / platform_stats['users'] * 100
print(platform_stats.to_string(index=False))

# =============================================================================
# 4. PLAYER SEGMENTATION (RFM + K-Means)
# =============================================================================
print("\n📊 BÖLÜM 4: OYUNCU SEGMENTASYONU")
print("-" * 40)

# Only paying users for segmentation
paying_users = user_data[user_data['is_paying'] == 1].copy()

# RFM-like features
# R: Days since install (proxy for recency)
# F: Purchase count (frequency)
# M: LTV (monetary)

paying_users['R'] = paying_users['days_since_install']
paying_users['F'] = paying_users['purchase_count']
paying_users['M'] = paying_users['ltv']

# Scale for clustering
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(paying_users[['R', 'F', 'M']])

# K-Means clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
paying_users['cluster'] = kmeans.fit_predict(rfm_scaled)

# Analyze clusters
cluster_stats = paying_users.groupby('cluster').agg({
    'user_id': 'count',
    'ltv': ['mean', 'sum'],
    'purchase_count': 'mean',
    'days_since_install': 'mean'
}).round(2)
cluster_stats.columns = ['users', 'avg_ltv', 'total_ltv', 'avg_purchases', 'avg_days']

# Assign segment names based on LTV
cluster_order = cluster_stats['avg_ltv'].sort_values(ascending=False).index.tolist()
segment_names = {cluster_order[0]: 'Whale', cluster_order[1]: 'Dolphin', 
                 cluster_order[2]: 'Minnow', cluster_order[3]: 'Small Fish'}

paying_users['segment'] = paying_users['cluster'].map(segment_names)

print("\n🔹 Segment Profilleri:")
segment_profile = paying_users.groupby('segment').agg({
    'user_id': 'count',
    'ltv': ['mean', 'min', 'max', 'sum'],
    'purchase_count': 'mean'
}).round(2)
segment_profile.columns = ['users', 'avg_ltv', 'min_ltv', 'max_ltv', 'total_ltv', 'avg_purchases']
segment_profile = segment_profile.sort_values('avg_ltv', ascending=False)
print(segment_profile.to_string())

# Add free users as a segment
user_data_segmented = user_data.copy()
user_data_segmented['segment'] = 'Free'

# Map paying users to their segments
paying_segment_map = paying_users.set_index('user_id')['segment'].to_dict()
user_data_segmented['segment'] = user_data_segmented.apply(
    lambda x: paying_segment_map.get(x['user_id'], 'Free'), axis=1
)

print("\n🔹 Tüm Kullanıcı Segmentleri:")
all_segments = user_data_segmented.groupby('segment').agg({
    'user_id': 'count',
    'total_spend': 'sum',
    'ltv': 'mean'
}).round(2)
all_segments.columns = ['users', 'total_revenue', 'avg_ltv']
all_segments['pct_users'] = (all_segments['users'] / all_segments['users'].sum() * 100).round(1)
all_segments['pct_revenue'] = (all_segments['total_revenue'] / all_segments['total_revenue'].sum() * 100).round(1)
print(all_segments.to_string())

# =============================================================================
# 5. LTV PREDICTION MODEL
# =============================================================================
print("\n📊 BÖLÜM 5: LTV TAHMİN MODELİ")
print("-" * 40)

# Prepare features for LTV prediction
# Features: source, platform, days_since_install, version info
model_data = user_data.copy()

# Encode categorical variables
le_source = LabelEncoder()
le_platform = LabelEncoder()

model_data['source_encoded'] = le_source.fit_transform(model_data['source'])
model_data['platform_encoded'] = le_platform.fit_transform(model_data['platform'])

# Extract version number (simplified)
model_data['version_major'] = model_data['version'].astype(str).str.extract(r'^(\d+)').astype(float).fillna(2)

# Features and target
feature_cols = ['source_encoded', 'platform_encoded', 'days_since_install', 'version_major']
X = model_data[feature_cols]
y = model_data['ltv']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {len(X_train):,} samples")
print(f"Test set: {len(X_test):,} samples")

# Train multiple models
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
    'LightGBM': LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
}

results = []
best_model = None
best_score = -float('inf')

print("\n🔹 Model Performansları:")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results.append({'Model': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2})
    print(f"{name:15} | MAE: {mae:.3f} | RMSE: {rmse:.3f} | R²: {r2:.3f}")
    
    if r2 > best_score:
        best_score = r2
        best_model = model
        best_model_name = name

print(f"\n✅ En iyi model: {best_model_name} (R²: {best_score:.3f})")

# Feature importance
if hasattr(best_model, 'feature_importances_'):
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\n🔹 Feature Importance:")
    print(importance.to_string(index=False))

# =============================================================================
# 6. UA & ROAS OPTIMIZATION
# =============================================================================
print("\n📊 BÖLÜM 6: UA & ROAS OPTİMİZASYONU")
print("-" * 40)

# Calculate CAC per channel
# Group ad_spend by platform (ad_platform)
ad_spend_by_channel = ad_spend.groupby('ad_platform')['ad_spend'].sum().reset_index()
ad_spend_by_channel.columns = ['channel', 'total_spend']

# Map channel names to match user source
channel_mapping = {
    'Facebook Ads': 'Facebook Ads',
    'Google Ads': 'Google Ads',
    'TikTok Ads': 'TikTok Ads'
}

# Users per channel (excluding organic)
users_per_channel = user_data[user_data['source'] != 'organic'].groupby('source').agg({
    'user_id': 'count',
    'total_spend': 'sum',
    'ltv': 'mean',
    'is_paying': 'sum'
}).reset_index()
users_per_channel.columns = ['channel', 'users', 'revenue', 'avg_ltv', 'paying_users']

# Merge with ad spend
ua_metrics = users_per_channel.merge(ad_spend_by_channel, on='channel', how='left')

# Calculate metrics
ua_metrics['CAC'] = ua_metrics['total_spend'] / ua_metrics['users']
ua_metrics['LTV_CAC_ratio'] = ua_metrics['avg_ltv'] / ua_metrics['CAC']
ua_metrics['ROAS'] = ua_metrics['revenue'] / ua_metrics['total_spend']
ua_metrics['conversion_rate'] = ua_metrics['paying_users'] / ua_metrics['users'] * 100

print("\n🔹 Channel Performance Metrics:")
print(ua_metrics[['channel', 'users', 'total_spend', 'CAC', 'avg_ltv', 'LTV_CAC_ratio', 'ROAS', 'conversion_rate']].round(3).to_string(index=False))

# Budget allocation recommendation
print("\n🔹 Bütçe Allocation Önerisi:")
ua_metrics['efficiency_score'] = ua_metrics['LTV_CAC_ratio'] * ua_metrics['conversion_rate']
ua_metrics['recommended_budget_pct'] = (ua_metrics['efficiency_score'] / ua_metrics['efficiency_score'].sum() * 100).round(1)

for _, row in ua_metrics.sort_values('efficiency_score', ascending=False).iterrows():
    status = "🟢" if row['LTV_CAC_ratio'] > 1 else "🔴"
    print(f"{status} {row['channel']:15} | LTV/CAC: {row['LTV_CAC_ratio']:.2f} | ROAS: {row['ROAS']:.2f} | Önerilen Bütçe: {row['recommended_budget_pct']:.1f}%")

# =============================================================================
# 7. SUMMARY DASHBOARD DATA
# =============================================================================
print("\n📊 BÖLÜM 7: ÖZET")
print("-" * 40)

print(f"""
📈 GENEL METRİKLER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Toplam Kullanıcı:     {len(user_data):,}
Ödeme Yapan:          {user_data['is_paying'].sum():,} ({user_data['is_paying'].mean()*100:.1f}%)
Toplam Gelir:         ${user_data['total_spend'].sum():,.2f}
Ortalama LTV:         ${user_data[user_data['ltv']>0]['ltv'].mean():.2f}
ARPU:                 ${user_data['total_spend'].sum() / len(user_data):.3f}
ARPPU:                ${user_data[user_data['is_paying']==1]['total_spend'].mean():.2f}

🎯 SEGMENT DAĞILIMI
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

for segment in ['Whale', 'Dolphin', 'Minnow', 'Small Fish', 'Free']:
    if segment in all_segments.index:
        row = all_segments.loc[segment]
        print(f"{segment:12} | {int(row['users']):,} users ({row['pct_users']:.1f}%) | ${row['total_revenue']:,.0f} revenue ({row['pct_revenue']:.1f}%)")

print(f"""
💰 EN İYİ KANAL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{ua_metrics.loc[ua_metrics['efficiency_score'].idxmax(), 'channel']}
  - LTV/CAC Ratio: {ua_metrics.loc[ua_metrics['efficiency_score'].idxmax(), 'LTV_CAC_ratio']:.2f}
  - ROAS: {ua_metrics.loc[ua_metrics['efficiency_score'].idxmax(), 'ROAS']:.2f}

🤖 LTV TAHMİN MODELİ
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Model: {best_model_name}
R² Score: {best_score:.3f}
""")

# Save processed data for dashboard
user_data_segmented.to_csv('../data/processed_users.csv', index=False)
ua_metrics.to_csv('../data/ua_metrics.csv', index=False)
pd.DataFrame(results).to_csv('../data/model_results.csv', index=False)

print("\n✅ Veriler kaydedildi!")
print("   - data/processed_users.csv")
print("   - data/ua_metrics.csv")
print("   - data/model_results.csv")

# Save model
import joblib
joblib.dump(best_model, '../models/ltv_model.pkl')
joblib.dump(le_source, '../models/le_source.pkl')
joblib.dump(le_platform, '../models/le_platform.pkl')
print("   - models/ltv_model.pkl")
