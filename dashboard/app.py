"""
Player Value & Marketing Intelligence Dashboard
================================================
Streamlit Dashboard for LTV, Segmentation, and UA Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os

# Page config
st.set_page_config(
    page_title="Player Value & Marketing Intelligence",
    page_icon="🎮",
    layout="wide"
)

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# Load data
@st.cache_data
def load_data():
    users = pd.read_csv(os.path.join(PROJECT_DIR, 'data/processed_users.csv'))
    ua_metrics = pd.read_csv(os.path.join(PROJECT_DIR, 'data/ua_metrics.csv'))
    model_results = pd.read_csv(os.path.join(PROJECT_DIR, 'data/model_results.csv'))
    return users, ua_metrics, model_results

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(PROJECT_DIR, 'models/ltv_model.pkl'))
    le_source = joblib.load(os.path.join(PROJECT_DIR, 'models/le_source.pkl'))
    le_platform = joblib.load(os.path.join(PROJECT_DIR, 'models/le_platform.pkl'))
    return model, le_source, le_platform

try:
    users, ua_metrics, model_results = load_data()
    model, le_source, le_platform = load_model()
    data_loaded = True
except Exception as e:
    st.error(f"Error loading data: {e}")
    data_loaded = False

# Header
st.title("🎮 Player Value & Marketing Intelligence System")
st.markdown("---")

if not data_loaded:
    st.stop()

# Sidebar
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Select Page", ["Overview", "Player Segmentation", "UA & ROAS Analysis", "LTV Predictor"])

# =============================================================================
# PAGE 1: OVERVIEW
# =============================================================================
if page == "Overview":
    st.header("📈 Overview Dashboard")
    
    # KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Users", f"{len(users):,}")
    with col2:
        paying = users['is_paying'].sum()
        st.metric("Paying Users", f"{paying:,}", f"{paying/len(users)*100:.1f}%")
    with col3:
        revenue = users['total_spend'].sum()
        st.metric("Total Revenue", f"${revenue:,.2f}")
    with col4:
        arpu = revenue / len(users)
        st.metric("ARPU", f"${arpu:.3f}")
    with col5:
        arppu = users[users['is_paying']==1]['total_spend'].mean()
        st.metric("ARPPU", f"${arppu:.2f}")
    
    st.markdown("---")
    
    # Charts row 1
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("User Acquisition by Source")
        source_dist = users.groupby('source')['user_id'].count().reset_index()
        source_dist.columns = ['Source', 'Users']
        fig = px.pie(source_dist, values='Users', names='Source', 
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Revenue by Source")
        revenue_dist = users.groupby('source')['total_spend'].sum().reset_index()
        revenue_dist.columns = ['Source', 'Revenue']
        fig = px.bar(revenue_dist, x='Source', y='Revenue', 
                     color='Source', color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Charts row 2
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Conversion Rate by Source")
        conv_data = users.groupby('source').agg({
            'user_id': 'count',
            'is_paying': 'sum'
        }).reset_index()
        conv_data['Conversion Rate'] = conv_data['is_paying'] / conv_data['user_id'] * 100
        conv_data.columns = ['Source', 'Users', 'Paying', 'Conversion Rate']
        fig = px.bar(conv_data, x='Source', y='Conversion Rate',
                     color='Conversion Rate', color_continuous_scale='RdYlGn')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Platform Distribution")
        platform_dist = users.groupby('platform').agg({
            'user_id': 'count',
            'total_spend': 'sum'
        }).reset_index()
        platform_dist.columns = ['Platform', 'Users', 'Revenue']
        fig = px.bar(platform_dist, x='Platform', y=['Users', 'Revenue'],
                     barmode='group', color_discrete_sequence=['#2ecc71', '#3498db'])
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE 2: PLAYER SEGMENTATION
# =============================================================================
elif page == "Player Segmentation":
    st.header("🎯 Player Segmentation")
    
    # Segment stats
    segment_stats = users.groupby('segment').agg({
        'user_id': 'count',
        'total_spend': 'sum',
        'ltv': 'mean'
    }).reset_index()
    segment_stats.columns = ['Segment', 'Users', 'Revenue', 'Avg LTV']
    segment_stats['% Users'] = (segment_stats['Users'] / segment_stats['Users'].sum() * 100).round(1)
    segment_stats['% Revenue'] = (segment_stats['Revenue'] / segment_stats['Revenue'].sum() * 100).round(1)
    
    # Order segments
    segment_order = ['Whale', 'Dolphin', 'Minnow', 'Small Fish', 'Free']
    segment_stats['Segment'] = pd.Categorical(segment_stats['Segment'], categories=segment_order, ordered=True)
    segment_stats = segment_stats.sort_values('Segment')
    
    # KPI Cards for segments
    st.subheader("Segment Overview")
    cols = st.columns(5)
    colors = {'Whale': '🐋', 'Dolphin': '🐬', 'Minnow': '🐟', 'Small Fish': '🐠', 'Free': '🆓'}
    
    for i, (_, row) in enumerate(segment_stats.iterrows()):
        with cols[i]:
            st.markdown(f"### {colors.get(row['Segment'], '')} {row['Segment']}")
            st.metric("Users", f"{int(row['Users']):,}", f"{row['% Users']:.1f}%")
            st.metric("Revenue", f"${row['Revenue']:,.0f}", f"{row['% Revenue']:.1f}%")
            if row['Avg LTV'] > 0:
                st.metric("Avg LTV", f"${row['Avg LTV']:.2f}")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("User Distribution by Segment")
        fig = px.pie(segment_stats[segment_stats['Segment'] != 'Free'], 
                     values='Users', names='Segment',
                     color='Segment',
                     color_discrete_map={'Whale': '#e74c3c', 'Dolphin': '#3498db', 
                                        'Minnow': '#2ecc71', 'Small Fish': '#f39c12'})
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Revenue Contribution by Segment")
        fig = px.pie(segment_stats[segment_stats['Segment'] != 'Free'], 
                     values='Revenue', names='Segment',
                     color='Segment',
                     color_discrete_map={'Whale': '#e74c3c', 'Dolphin': '#3498db', 
                                        'Minnow': '#2ecc71', 'Small Fish': '#f39c12'})
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    # Segment by Source analysis
    st.subheader("Segment Distribution by Acquisition Source")
    segment_source = users[users['segment'] != 'Free'].groupby(['source', 'segment']).size().reset_index(name='count')
    fig = px.bar(segment_source, x='source', y='count', color='segment',
                 color_discrete_map={'Whale': '#e74c3c', 'Dolphin': '#3498db', 
                                    'Minnow': '#2ecc71', 'Small Fish': '#f39c12'},
                 barmode='stack')
    fig.update_layout(xaxis_title="Acquisition Source", yaxis_title="Paying Users")
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE 3: UA & ROAS ANALYSIS
# =============================================================================
elif page == "UA & ROAS Analysis":
    st.header("💰 User Acquisition & ROAS Analysis")
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_spend = ua_metrics['total_spend'].sum()
        st.metric("Total Ad Spend", f"${total_spend:,.0f}")
    with col2:
        total_revenue = ua_metrics['revenue'].sum()
        st.metric("Total Revenue (Paid)", f"${total_revenue:,.2f}")
    with col3:
        overall_roas = total_revenue / total_spend
        st.metric("Overall ROAS", f"{overall_roas:.3f}")
    with col4:
        avg_cac = ua_metrics['CAC'].mean()
        st.metric("Avg CAC", f"${avg_cac:.2f}")
    
    st.markdown("---")
    
    # Channel comparison
    st.subheader("Channel Performance Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(ua_metrics, x='channel', y=['CAC', 'avg_ltv'],
                     barmode='group', title="CAC vs Average LTV by Channel",
                     color_discrete_sequence=['#e74c3c', '#2ecc71'])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(ua_metrics, x='channel', y='LTV_CAC_ratio',
                     title="LTV/CAC Ratio by Channel",
                     color='LTV_CAC_ratio', color_continuous_scale='RdYlGn')
        fig.add_hline(y=1, line_dash="dash", line_color="red", 
                      annotation_text="Break-even (1.0)")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # ROAS and Conversion
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(ua_metrics, x='channel', y='ROAS',
                     title="ROAS by Channel",
                     color='ROAS', color_continuous_scale='RdYlGn')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(ua_metrics, x='channel', y='conversion_rate',
                     title="Conversion Rate by Channel (%)",
                     color='conversion_rate', color_continuous_scale='RdYlGn')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Budget Recommendation
    st.markdown("---")
    st.subheader("💡 Budget Allocation Recommendation")
    
    fig = px.pie(ua_metrics, values='recommended_budget_pct', names='channel',
                 title="Recommended Budget Distribution",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed metrics table
    st.subheader("Detailed Channel Metrics")
    display_metrics = ua_metrics[['channel', 'users', 'paying_users', 'total_spend', 
                                   'revenue', 'CAC', 'avg_ltv', 'LTV_CAC_ratio', 
                                   'ROAS', 'conversion_rate', 'recommended_budget_pct']].copy()
    display_metrics.columns = ['Channel', 'Users', 'Paying Users', 'Ad Spend ($)', 
                               'Revenue ($)', 'CAC ($)', 'Avg LTV ($)', 'LTV/CAC', 
                               'ROAS', 'Conv. Rate (%)', 'Rec. Budget (%)']
    st.dataframe(display_metrics.round(3), use_container_width=True, hide_index=True)

# =============================================================================
# PAGE 4: LTV PREDICTOR
# =============================================================================
elif page == "LTV Predictor":
    st.header("🤖 LTV Prediction Tool")
    
    # Model info
    st.subheader("Model Performance")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model", "XGBoost")
    with col2:
        st.metric("R² Score", "0.016")
    with col3:
        st.metric("MAE", "0.614")
    
    st.warning("⚠️ Not: Model performansı düşük çünkü mevcut veri setinde LTV tahmin etmek için yeterli early-day behavior verisi yok. Gerçek senaryolarda Day 1-7 oynanış verileri (session sayısı, level, IAP girişimleri vb.) kullanılır.")
    
    st.markdown("---")
    
    # Prediction form
    st.subheader("Predict New User LTV")
    
    col1, col2 = st.columns(2)
    
    with col1:
        source = st.selectbox("Acquisition Source", 
                              ['Facebook Ads', 'Google Ads', 'TikTok Ads', 'organic'])
        platform = st.selectbox("Platform", ['android', 'ios'])
    
    with col2:
        days_since_install = st.slider("Days Since Install", 0, 30, 7)
        version_major = st.number_input("App Version (Major)", min_value=1, max_value=3, value=2)
    
    if st.button("Predict LTV", type="primary"):
        # Prepare input
        try:
            source_encoded = le_source.transform([source])[0]
        except:
            source_encoded = 0
        try:
            platform_encoded = le_platform.transform([platform])[0]
        except:
            platform_encoded = 0
        
        input_data = np.array([[source_encoded, platform_encoded, days_since_install, version_major]])
        
        # Predict
        predicted_ltv = model.predict(input_data)[0]
        predicted_ltv = max(0, predicted_ltv)  # Ensure non-negative
        
        # Display result
        st.success(f"### Predicted LTV: ${predicted_ltv:.2f}")
        
        # Segment assignment
        if predicted_ltv >= 5.75:
            segment = "🐋 Whale"
        elif predicted_ltv >= 4.0:
            segment = "🐬 Dolphin"
        elif predicted_ltv >= 3.0:
            segment = "🐟 Minnow"
        elif predicted_ltv > 0:
            segment = "🐠 Small Fish"
        else:
            segment = "🆓 Free (Likely)"
        
        st.info(f"Predicted Segment: {segment}")
    
    # Feature importance
    st.markdown("---")
    st.subheader("Feature Importance")
    
    importance_df = pd.DataFrame({
        'Feature': ['Days Since Install', 'Platform', 'Source', 'Version'],
        'Importance': [0.663, 0.197, 0.140, 0.000]
    })
    
    fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                 color='Importance', color_continuous_scale='Blues')
    fig.update_layout(coloraxis_showscale=False, yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("*Player Value & Marketing Intelligence System | Built with Streamlit*")
