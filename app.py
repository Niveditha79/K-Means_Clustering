





import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans

# Set layout parameters
st.set_page_config(
    page_title="SaaS Customer Segmentation Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MODERN THEMING & STYLING CUSTOM CSS ---
st.markdown("""
    <style>
    /* Import Premium Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    
    /* Main Background & Padding */
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* Title and Header Container */
    .header-container {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        padding: 30px 40px;
        border-radius: 16px;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 10px 15px -3px rgba(15, 23, 42, 0.1);
    }
    .header-title {
        font-size: 32px;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 8px;
    }
    .header-subtitle {
        font-size: 15px;
        color: #94A3B8;
        font-weight: 400;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] .stMarkdown h1, 
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] p {
        color: #F1F5F9 !important;
    }
    
    /* Segment Card Outputs */
    .segment-card {
        background: #FFFFFF;
        padding: 24px;
        border-radius: 16px;
        border-left: 6px solid #4F46E5;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        margin-bottom: 20px;
    }
    .segment-title {
        font-size: 14px;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .segment-value {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A;
        margin: 8px 0;
    }
    .segment-desc {
        font-size: 14px;
        color: #475569;
        line-height: 1.5;
    }
    </style>
""", unsafe_allow_html=True)

# Custom KPI Card Helper
def kpi_card(title, value, subtext, icon, color_theme="#4F46E5"):
    return f"""
    <div style="background-color: #ffffff; padding: 20px; border-radius: 16px; 
                box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); border-top: 4px solid {color_theme}; 
                margin-bottom: 15px; display: flex; flex-direction: column; justify-content: space-between;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 13px; color: #64748B; font-weight: 600; text-transform: uppercase;">{title}</span>
            <span style="font-size: 20px;">{icon}</span>
        </div>
        <div style="font-size: 28px; font-weight: 800; color: #0F172A; margin: 10px 0 5px 0;">{value}</div>
        <div style="font-size: 12px; color: #94A3B8;">{subtext}</div>
    </div>
    """

# --- Header Section ---
st.markdown("""
    <div class="header-container">
        <div class="header-title">🔮 Mall Customer Segmentation Hub</div>
        <div class="header-subtitle">Analyze, visualize, and identify core retail marketing segments using K-Means ML algorithms.</div>
    </div>
""", unsafe_allow_html=True)

# --- Asset Loaders ---
@st.cache_resource
def load_segmentation_assets():
    m_path, s_path, meta_path = "models/kmeans_model.pkl", "models/scaler.pkl", "models/metadata.json"
    if os.path.exists(m_path) and os.path.exists(s_path) and os.path.exists(meta_path):
        with open(m_path, "rb") as f:
            model = pickle.load(f)
        with open(s_path, "rb") as f:
            scaler = pickle.load(f)
        with open(meta_path, "rb") as f:
            meta = json.load(f)
        return model, scaler, meta["features"]
    return None, None, None

@st.cache_data
def load_mall_dataset():
    path = "data/Mall_Customers.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

kmeans, scaler, features = load_segmentation_assets()
df = load_mall_dataset()

if kmeans is None or df is None:
    st.error("⚠️ Pipeline components not found. Run 'model_training.py' to generate your data and models first.")
    st.stop()

# --- Custom Discrete Color Palette for Clusters ---
color_palette = ['#4F46E5', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#EC4899', '#06B6D4']

# --- Sidebar Controls ---
st.sidebar.markdown("<h3 style='margin-top:0;'>Navigation</h3>", unsafe_allow_html=True)
active_view = st.sidebar.radio(
    "Go To View:", 
    ["Dashboard Overview", "Elbow Curve Solver", "Cluster Segmentation Map", "Classify Customer"],
    label_visibility="collapsed"
)

# Process active dataset segments for visualizations
X_scaled = scaler.transform(df[features])
df_clustered = df.copy()
df_clustered['Segment'] = kmeans.predict(X_scaled)
df_clustered['Segment_Label'] = df_clustered['Segment'].apply(lambda x: f"Segment {x}")

# ==================== VIEW 1: DASHBOARD OVERVIEW ====================
if active_view == "Dashboard Overview":
    st.subheader("📋 Demographics & High-Level Insights")
    
    # Grid of Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Total Customers", f"{len(df)}", "Active Retail Sample", "👥", "#4F46E5"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Average Customer Age", f"{df['Age'].mean():.1f} yrs", "All Recorded Demographics", "📅", "#10B981"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Average Annual Income", f"${df['Annual Income (k$)'].mean():.1f}k", "Regional Scale Factor", "💰", "#F59E0B"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("Average Spending Score", f"{df['Spending Score (1-100)'].mean():.1f}/100", "Overall Loyalty Index", "🛍️", "#EF4444"), unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 2])
    with col_l:
        with st.container(border=True):
            st.markdown("#### **Customer Records Table**")
            st.dataframe(df.head(10), use_container_width=True, height=290)
    with col_r:
        with st.container(border=True):
            st.markdown("#### **Customer Gender Mix**")
            gender_counts = df['Gender'].value_counts().reset_index()
            fig_gender = px.pie(
                gender_counts, values='count', names='Gender',
                hole=0.4,
                color_discrete_sequence=['#4F46E5', '#EC4899']
            )
            fig_gender.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                height=260,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_gender, use_container_width=True)

# ==================== VIEW 2: ELBOW CURVE ====================
elif active_view == "Elbow Curve Solver":
    st.subheader("📈 Optimization Metric Solver")
    
    with st.container(border=True):
        st.markdown(
            "This view calculates the optimal parameter cluster counts ($K$) using the **Elbow Method**."
        )
        
        @st.cache_data
        def get_elbow_values():
            X_scaled_data = scaler.transform(df[features])
            values = []
            k_list = list(range(1, 11))
            for k in k_list:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(X_scaled_data)
                values.append(km.inertia_)
            return k_list, values

        k_range, inertias = get_elbow_values()
        
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(
            x=k_range, y=inertias, 
            mode='lines+markers',
            line=dict(color='#0F172A', width=3, shape='spline'),
            marker=dict(size=10, color='#6366F1', line=dict(color='#FFFFFF', width=2))
        ))
        
        # Style Plotly Plot
        fig_elbow.update_layout(
            title="Within-Cluster Distance (Inertia Curve)",
            title_font=dict(size=16, family="Plus Jakarta Sans", weight="bold"),
            xaxis=dict(title="Number of Clusters (K)", gridcolor="#E2E8F0", showgrid=True),
            yaxis=dict(title="Inertia", gridcolor="#E2E8F0", showgrid=True),
            template="plotly_white",
            height=400,
            margin=dict(l=40, r=40, t=50, b=40)
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

# ==================== VIEW 3: CLUSTER MAPPING ====================
elif active_view == "Cluster Segmentation Map":
    st.subheader("🎯 Active Customer Segments Plot")
    
    with st.container(border=True):
        st.markdown("#### Plot Setup")
        col_x, col_y, col_type = st.columns(3)
        with col_x:
            x_axis = st.selectbox("X-Axis Feature", features, index=1)
        with col_y:
            y_axis = st.selectbox("Y-Axis Feature", features, index=2)
        with col_type:
            use_3d_plot = st.checkbox("Render as 3D Coordinate Plot", value=False)
            z_axis = None
            if use_3d_plot:
                z_axis = st.selectbox("Z-Axis Feature", features, index=0)

    # Visualization Generation
    if use_3d_plot and z_axis:
        fig_scatter = px.scatter_3d(
            df_clustered, x=x_axis, y=y_axis, z=z_axis,
            color='Segment_Label', opacity=0.85,
            color_discrete_sequence=color_palette,
            hover_data=['CustomerID', 'Gender'],
            height=600
        )
    else:
        fig_scatter = px.scatter(
            df_clustered, x=x_axis, y=y_axis,
            color='Segment_Label',
            color_discrete_sequence=color_palette,
            hover_data=['CustomerID', 'Gender'],
            height=500
        )
        fig_scatter.update_traces(
            marker=dict(size=11, line=dict(width=1.5, color='#FFFFFF')),
            selector=dict(mode='markers')
        )
        fig_scatter.update_layout(
            template="plotly_white",
            legend_title_text='Identified Segments',
            xaxis=dict(gridcolor="#F1F5F9"),
            yaxis=dict(gridcolor="#F1F5F9"),
            margin=dict(l=40, r=40, t=20, b=40)
        )

    with st.container(border=True):
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Statistical Summary Table
    with st.container(border=True):
        st.markdown("#### **Segment Characteristic Means**")
        means_df = df_clustered.groupby('Segment_Label')[features].mean().reset_index()
        st.dataframe(
            means_df.style.background_gradient(cmap='Blues', subset=features), 
            use_container_width=True
        )

# ==================== VIEW 4: CLASSIFY CUSTOMER ====================
elif active_view == "Classify Customer":
    st.subheader("🔮 Target Customer Group Predictor")
    
    col_input, col_result = st.columns([1, 1])
    
    with col_input:
        with st.container(border=True):
            st.markdown("#### **Enter Customer Metrics**")
            age_val = st.slider("Shopper Age (Years)", 18, 100, 30)
            income_val = st.number_input("Annual Income (k$)", min_value=10, max_value=200, value=50, step=5)
            score_val = st.slider("Spending Index (1-100)", 1, 100, 50)
            
            st.write("")
            calculate = st.button("Evaluate Cluster Assignment", type="primary", use_container_width=True)
            
    with col_result:
        if calculate:
            # Build DataFrame
            raw_values = pd.DataFrame([[age_val, income_val, score_val]], columns=features)
            
            # Predict Cluster
            scaled_values = scaler.transform(raw_values)
            assigned_segment = kmeans.predict(scaled_values)[0]
            
            # Mappings for intuitive retail customer descriptors
            descriptions = {
                0: {
                    "label": "Sensible / Mid-range Consumers",
                    "desc": "Middle-income earners who demonstrate balanced spending scores. These clients prioritize value and constitute a stable, predictable segment.",
                    "theme": "#4F46E5"
                },
                1: {
                    "label": "High-Earners (Conservative)",
                    "desc": "Customers with substantial annual earnings but conservative shopping tendencies. They are highly calculated and often seek high-ticket quality items over frequent purchases.",
                    "theme": "#10B981"
                },
                2: {
                    "label": "Spendthrift Shoppers",
                    "desc": "Low-to-moderate earners who maintain high spending scores. They react enthusiastically to trend-based marketing campaigns, impulse buying triggers, and active promotional schemes.",
                    "theme": "#F59E0B"
                },
                3: {
                    "label": "Affluent VIP Shoppers",
                    "desc": "High annual earnings paired with high spending indices. This is the prime target audience for luxury memberships, exclusive premium access, and high-margin product offerings.",
                    "theme": "#EF4444"
                },
                4: {
                    "label": "Frugal Shoppers",
                    "desc": "Lower relative income brackets coupled with highly reserved shopping behaviors. They are highly price-sensitive and respond exclusively to clearance structures or standard discount offers.",
                    "theme": "#8B5CF6"
                }
            }
            
            info = descriptions.get(assigned_segment, {
                "label": f"Segment {assigned_segment}", 
                "desc": "General consumer group characterized by standard demographic traits.", 
                "theme": "#4F46E5"
            })
            
            # Custom styled output card
            st.markdown(f"""
                <div class="segment-card" style="border-left-color: {info['theme']};">
                    <div class="segment-title">Prediction Result</div>
                    <div class="segment-value" style="color: {info['theme']};">{info['label']}</div>
                    <hr style="border: 0; border-top: 1px solid #E2E8F0; margin: 15px 0;">
                    <div class="segment-desc">{info['desc']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Progress bar matching score
            st.markdown(f"**Customer Loyalty Potential (Spending Score Context):**")
            st.progress(score_val / 100.0)
        else:
            with st.container(border=True):
                st.markdown("""
                    <div style="text-align: center; padding: 60px 20px; color: #64748B;">
                        <span style="font-size: 40px;">🔮</span>
                        <h4 style="margin-top: 15px; font-weight: 600;">Awaiting Input</h4>
                        <p style="font-size: 14px;">Adjust user attributes and click the evaluate button to determine their target cluster category.</p>
                    </div>
                """, unsafe_allow_html=True)