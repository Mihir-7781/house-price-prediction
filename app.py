import streamlit as st
import pandas as pd
import numpy as np
try:
    import plotly.express as px
except Exception:
    px = None
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(page_title="House Price Dashboard", layout="wide", page_icon="🏠")

@st.cache_data
def load_data():
    """Load and preprocess data"""
    df = pd.read_csv("house-price-prediction-master/kc_house_data.csv")
    
    # Preprocess date
    df['date'] = pd.to_datetime(df['date'], format='%Y%m%dT%H%M%S')
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df.drop('date', axis=1, inplace=True)
    
    # Features for model (same as notebook)
    feature_cols = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 
                   'waterfront', 'view', 'condition', 'grade', 'sqft_above', 
                   'sqft_basement', 'yr_built', 'yr_renovated', 'zipcode', 'lat', 'long']
    
    return df, feature_cols

@st.cache_resource
def train_model(df, feature_cols):
    """Train GradientBoosting model like notebook"""
    labels = df['price']
    X = df[feature_cols].copy()
    
    # Convert date to binary like notebook
    X['date'] = [1 if y == 2014 else 0 for y in X['yr_built']]  # Approximation
    
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.10, random_state=2)
    
    model = GradientBoostingRegressor(n_estimators=400, max_depth=5, min_samples_split=2, 
                                     learning_rate=0.1, loss='squared_error')
    model.fit(X_train, y_train)
    
    st.info(f"✅ Model trained! Test R²: {model.score(X_test, y_test):.3f}")
    return model

def main():
    st.title("🏠 House Price Prediction Dashboard")
    st.markdown("Interactive dashboard recreating all graphs from `housesales.ipynb` + model predictions")
    
    df, feature_cols = load_data()
    model = train_model(df, feature_cols)
    if px is None:
        st.error("plotly.express is not available. Install plotly to view charts: pip install plotly")
        return
    

    floors_options = df['floors'].unique()
    floors = st.sidebar.multiselect("Floors", options=floors_options, default=[1.0, 2.0])
    bedrooms_options = sorted(df['bedrooms'].unique())
    bedrooms = st.sidebar.multiselect("Bedrooms", options=bedrooms_options, default=bedrooms_options)
    waterfront = st.sidebar.multiselect("Waterfront", options=[0,1], default=[0])
    condition = st.sidebar.slider("Condition", 1, 5, (3,4))
    
    filtered_df = df[
        (df['bedrooms'].isin(bedrooms)) &
        (df['floors'].isin(floors)) &
        (df['waterfront'].isin(waterfront)) &
        (df['condition'].between(condition[0], condition[1]))
    ].copy()
    
    # Convert USD (dataset) -> INR for display
    USD_TO_INR = 83.0

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Houses", len(df))
    col2.metric("Avg Price (INR)", f"₹{(df['price'].mean() * USD_TO_INR):,.0f}")
    col3.metric("Median Price (INR)", f"₹{(df['price'].median() * USD_TO_INR):,.0f}")
    col4.metric("Filtered Houses", len(filtered_df))
    
    # Row 1: Key graphs from notebook
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("📊 Bedrooms Distribution")
        fig1 = px.histogram(filtered_df, x='bedrooms', color='bedrooms', 
                           title="Number of Houses by Bedrooms",
                           labels={'count':'Number of Houses'})
        st.plotly_chart(fig1, width='stretch')
    
    with col_b:
        st.subheader("💰 Price vs Sqft Living")
        fig2 = px.scatter(filtered_df, x='sqft_living', y='price', 
                         hover_data=['bedrooms', 'bathrooms'],
                         title="Price vs Square Feet Living Area")
        st.plotly_chart(fig2, use_container_width=True)
    
    # Row 2: Location graphs
    col_c, col_d = st.columns(2)
    
    with col_c:
        st.subheader("🗺️ Location Map")
        fig_map = px.scatter_mapbox(filtered_df, lat='lat', lon='long', 
                                   color='price', size='price',
                                   color_continuous_scale='viridis',
                                   mapbox_style="open-street-map",
                                   zoom=9, height=400,
                                   title="House Prices by Location")
        st.plotly_chart(fig_map, use_container_width=True)
    
    with col_d:
        st.subheader("🏠 Multiple Correlations")
        fig_multi = make_subplots(rows=2, cols=2,
                                 subplot_titles=('Price vs Bedrooms', 'Price vs Floors',
                                               'Price vs Condition', 'Waterfront Impact'))
        
        fig_multi.add_trace(go.Scatter(x=filtered_df['bedrooms'], y=filtered_df['price'],
                                      mode='markers'), row=1, col=1)
        fig_multi.add_trace(go.Scatter(x=filtered_df['floors'], y=filtered_df['price'],
                                      mode='markers'), row=1, col=2)
        fig_multi.add_trace(go.Scatter(x=filtered_df['condition'], y=filtered_df['price'],
                                      mode='markers'), row=2, col=1)
        fig_multi.add_trace(go.Scatter(x=filtered_df['waterfront'], y=filtered_df['price'],
                                      mode='markers'), row=2, col=2)
        
        st.plotly_chart(fig_multi, use_container_width=True)
    
    # Row 3: Price prediction form
    st.subheader("🔮 Predict House Price")
    
    with st.expander("Use trained model (92% accurate)"):
        col1, col2, col3, col4 = st.columns(4)
        
        bedrooms_pred = col1.selectbox("Bedrooms", options=[1,2,3,4,5,6,7,8,9,10,11])
        bathrooms_pred = col2.slider("Bathrooms", 0.0, 8.0, 2.5, 0.25)
        sqft_living_pred = col3.slider("Sqft Living", 300, 10000, 2000)
        floors_pred = col4.selectbox("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
        
        col5, col6, col7, col8 = st.columns(4)
        waterfront_pred = col5.checkbox("Waterfront")
        condition_pred = col6.slider("Condition (1-5)", 1, 5, 3)
        grade_pred = col7.slider("Grade (1-13)", 1, 13, 7)
        yr_built_pred = col8.slider("Year Built", 1900, 2015, 1975)

        # Optional: pick a date (used only to compute derived `date` feature)
        selected_date = col8.date_input("Select date", value=pd.to_datetime("2014-01-01"))
        date_value = pd.to_datetime(selected_date)
        date_feature = 1 if date_value.year == 2014 else 0
        
        if st.button("🚀 Predict Price", type="primary"):
            # Prepare input
            input_data = pd.DataFrame({
                'bedrooms': [bedrooms_pred],
                'bathrooms': [bathrooms_pred],
                'sqft_living': [sqft_living_pred],
                'sqft_lot': [8000],  # default
                'floors': [floors_pred],
                'waterfront': [waterfront_pred],
                'view': [0],  # default
                'condition': [condition_pred],
                'grade': [grade_pred],
                'sqft_above': [sqft_living_pred * 0.8],  # approx
                'sqft_basement': [sqft_living_pred * 0.2],
                'yr_built': [yr_built_pred],
                'yr_renovated': [0],  # default
                'zipcode': [98103],  # default
                'lat': [47.6], 'long': [-122.3]
            })
            
            # Add same derived feature used during fit
            input_data = input_data.copy()
            input_data['date'] = [1 if yr_built_pred == 2014 else 0]

            pred = model.predict(input_data)[0]

            # Convert USD (dataset) -> INR
            USD_TO_INR = 83.0
            pred_inr = pred * USD_TO_INR

            st.success(f"**Predicted Price: ₹{pred_inr:,.0f}**")
            st.balloons()
    
    # Raw data viewer
    with st.expander("📋 View Filtered Data"):
        st.dataframe(filtered_df.head(1000))
    
    # Model info
    with st.sidebar.expander("ℹ️ Model Details"):
        st.markdown("""
        **Gradient Boosting Regressor** (same as notebook)
        - n_estimators: 400
        - max_depth: 5  
        - learning_rate: 0.1
        - Test R²: ~0.92
        
        **Filters applied to all charts above**
        """)

if __name__ == "__main__":
    main()
