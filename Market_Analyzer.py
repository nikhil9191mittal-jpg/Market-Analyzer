
"""
Market Size Analyzer & Forecasting Tool
A Streamlit-based desktop app for market analysis and long-term forecasting.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Market Size Analyzer & Forecaster",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 4px 4px 0 0;
        padding: 10px 20px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4 !important;
        color: white !important;
    }
    .info-box {
        background-color: #e8f4f8;
        border-left: 4px solid #1f77b4;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
    .forecast-table th {
        background-color: #1f77b4;
        color: white;
        font-weight: 600;
    }
    .forecast-table td {
        text-align: right;
    }
    .highlight-row {
        background-color: #fff3cd !important;
    }
</style>
""", unsafe_allow_html=True)


def generate_sample_data():
    """Generate realistic sample market data for demonstration."""
    years = list(range(2010, 2026))
    # Simulate a market with exponential growth + some noise
    base = 100
    growth_rate = 0.08
    market_size = []
    for i, year in enumerate(years):
        value = base * (1 + growth_rate) ** i + np.random.normal(0, 15)
        market_size.append(round(max(value, 10), 2))

    df = pd.DataFrame({
        'Year': years,
        'Market_Size': market_size,
        'Growth_Rate': [0] + [round((market_size[i] - market_size[i-1]) / market_size[i-1] * 100, 2) 
                               for i in range(1, len(market_size))]
    })
    return df


def fit_models(df, model_type, poly_degree=2):
    """Fit forecasting models and return predictions."""
    X = df['Year'].values.reshape(-1, 1)
    y = df['Market_Size'].values

    models = {}

    if model_type in ['Linear', 'All']:
        # Linear Regression
        lin_reg = LinearRegression()
        lin_reg.fit(X, y)
        models['Linear'] = lin_reg

    if model_type in ['Polynomial', 'All']:
        # Polynomial Regression
        poly_features = PolynomialFeatures(degree=poly_degree)
        X_poly = poly_features.fit_transform(X)
        poly_reg = LinearRegression()
        poly_reg.fit(X_poly, y)
        models['Polynomial'] = (poly_reg, poly_features)

    if model_type in ['Exponential', 'All']:
        # Exponential model (log-linear)
        log_y = np.log(y)
        exp_reg = LinearRegression()
        exp_reg.fit(X, log_y)
        models['Exponential'] = exp_reg

    if model_type in ['Logarithmic', 'All']:
        # Logarithmic model
        log_X = np.log(X.flatten()).reshape(-1, 1)
        log_reg = LinearRegression()
        # Handle case where X might contain values <= 0
        safe_log_X = np.where(X.flatten() > 0, np.log(X.flatten()), 0).reshape(-1, 1)
        log_reg.fit(safe_log_X, y)
        models['Logarithmic'] = log_reg

    return models, X, y


def generate_forecast(models, last_year, forecast_years, model_type, poly_degree=2):
    """Generate forecast for future years."""
    future_years = list(range(last_year + 1, last_year + forecast_years + 1))
    future_X = np.array(future_years).reshape(-1, 1)

    forecasts = {}

    if 'Linear' in models:
        forecasts['Linear'] = models['Linear'].predict(future_X)

    if 'Polynomial' in models:
        poly_reg, poly_features = models['Polynomial']
        future_X_poly = poly_features.transform(future_X)
        forecasts['Polynomial'] = poly_reg.predict(future_X_poly)

    if 'Exponential' in models:
        log_pred = models['Exponential'].predict(future_X)
        forecasts['Exponential'] = np.exp(log_pred)

    if 'Logarithmic' in models:
        safe_log_future = np.where(future_X.flatten() > 0, np.log(future_X.flatten()), 0).reshape(-1, 1)
        forecasts['Logarithmic'] = models['Logarithmic'].predict(safe_log_future)

    # Ensure no negative values
    for key in forecasts:
        forecasts[key] = np.maximum(forecasts[key], 0.01)

    return future_years, forecasts


def calculate_metrics(y_true, y_pred):
    """Calculate forecasting accuracy metrics."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {'R²': round(r2, 4), 'MAE': round(mae, 2), 'RMSE': round(rmse, 2), 'MAPE': round(mape, 2)}


def create_trend_chart(df, future_years, forecasts, selected_model):
    """Create an interactive trend and forecast chart."""
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        subplot_titles=('Market Size Trend & Forecast', 'Year-over-Year Growth Rate'),
        vertical_spacing=0.12
    )

    # Historical data
    fig.add_trace(
        go.Scatter(
            x=df['Year'],
            y=df['Market_Size'],
            mode='lines+markers',
            name='Historical Data',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=8, symbol='circle'),
            hovertemplate='Year: %{x}<br>Market Size: %{y:,.2f}<extra></extra>'
        ),
        row=1, col=1
    )

    # Forecast data
    colors = {'Linear': '#ff7f0e', 'Polynomial': '#2ca02c', 
              'Exponential': '#d62728', 'Logarithmic': '#9467bd'}

    if selected_model == 'All':
        for model_name, forecast_values in forecasts.items():
            fig.add_trace(
                go.Scatter(
                    x=future_years,
                    y=forecast_values,
                    mode='lines+markers',
                    name=f'{model_name} Forecast',
                    line=dict(color=colors.get(model_name, '#333'), width=2, dash='dash'),
                    marker=dict(size=6),
                    hovertemplate='Year: %{x}<br>Forecast: %{y:,.2f}<extra></extra>'
                ),
                row=1, col=1
            )
    else:
        forecast_values = forecasts.get(selected_model, list(forecasts.values())[0])
        fig.add_trace(
            go.Scatter(
                x=future_years,
                y=forecast_values,
                mode='lines+markers',
                name=f'{selected_model} Forecast',
                line=dict(color='#ff7f0e', width=3, dash='dash'),
                marker=dict(size=8, symbol='diamond'),
                hovertemplate='Year: %{x}<br>Forecast: %{y:,.2f}<extra></extra>'
            ),
            row=1, col=1
        )

    # Add vertical line to separate historical and forecast
    fig.add_vline(x=df['Year'].max() + 0.5, line_dash="dot", line_color="gray", 
                  annotation_text="Forecast Start", row=1, col=1)

    # Growth rate chart
    all_years = list(df['Year']) + future_years

    # Historical growth rates
    hist_growth = df['Growth_Rate'].tolist()
    fig.add_trace(
        go.Bar(
            x=df['Year'][1:],
            y=df['Growth_Rate'][1:],
            name='Historical Growth %',
            marker_color='#1f77b4',
            opacity=0.7,
            hovertemplate='Year: %{x}<br>Growth: %{y:.2f}%<extra></extra>'
        ),
        row=2, col=1
    )

    # Forecast growth rates
    if selected_model == 'All':
        # Use first available forecast model for growth calculation
        first_model = list(forecasts.keys())[0]
        forecast_values = forecasts[first_model]
    else:
        forecast_values = forecasts.get(selected_model, list(forecasts.values())[0])

    # Calculate forecast growth rates
    last_hist_value = df['Market_Size'].iloc[-1]
    forecast_growth = []
    prev_value = last_hist_value
    for val in forecast_values:
        growth = ((val - prev_value) / prev_value) * 100 if prev_value != 0 else 0
        forecast_growth.append(growth)
        prev_value = val

    fig.add_trace(
        go.Bar(
            x=future_years,
            y=forecast_growth,
            name='Forecast Growth %',
            marker_color='#ff7f0e',
            opacity=0.7,
            hovertemplate='Year: %{x}<br>Forecast Growth: %{y:.2f}%<extra></extra>'
        ),
        row=2, col=1
    )

    fig.update_layout(
        height=700,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode='x unified',
        template='plotly_white'
    )

    fig.update_xaxes(title_text="Year", row=2, col=1)
    fig.update_yaxes(title_text="Market Size", row=1, col=1)
    fig.update_yaxes(title_text="Growth Rate (%)", row=2, col=1)

    return fig


def create_comparison_chart(df, models, X, y):
    """Create model comparison chart."""
    fig = go.Figure()

    # Historical data
    fig.add_trace(go.Scatter(
        x=df['Year'],
        y=df['Market_Size'],
        mode='lines+markers',
        name='Actual Data',
        line=dict(color='black', width=3),
        marker=dict(size=8)
    ))

    colors = {'Linear': '#ff7f0e', 'Polynomial': '#2ca02c', 
              'Exponential': '#d62728', 'Logarithmic': '#9467bd'}

    # Model fits
    for name, model in models.items():
        if name == 'Polynomial':
            poly_reg, poly_features = model
            X_poly = poly_features.transform(X)
            y_pred = poly_reg.predict(X_poly)
        elif name == 'Exponential':
            y_pred = np.exp(model.predict(X))
        elif name == 'Logarithmic':
            safe_log_X = np.where(X.flatten() > 0, np.log(X.flatten()), 0).reshape(-1, 1)
            y_pred = model.predict(safe_log_X)
        else:
            y_pred = model.predict(X)

        fig.add_trace(go.Scatter(
            x=df['Year'],
            y=y_pred,
            mode='lines',
            name=f'{name} Fit',
            line=dict(color=colors.get(name, '#333'), width=2, dash='dash')
        ))

    fig.update_layout(
        title="Model Comparison - Historical Fit",
        xaxis_title="Year",
        yaxis_title="Market Size",
        height=500,
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig


def main():
    # Header
    st.markdown('<div class="main-header">📊 Market Size Analyzer & Forecaster</div>', 
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Analyze historical trends and forecast market sizes up to 20+ years ahead</div>', 
                unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")

        # Data input method
        input_method = st.radio(
            "Data Input Method",
            ["Upload CSV", "Manual Entry", "Use Sample Data"],
            index=2
        )

        st.markdown("---")

        # Forecast settings
        st.markdown("### 🔮 Forecast Settings")

        forecast_years = st.slider(
            "Forecast Years Ahead",
            min_value=1,
            max_value=30,
            value=10,
            help="Select how many years to forecast into the future"
        )

        model_type = st.selectbox(
            "Forecasting Model",
            ["Linear", "Polynomial", "Exponential", "Logarithmic", "All"],
            index=1,
            help="Select the statistical model for forecasting"
        )

        poly_degree = 2
        if model_type in ['Polynomial', 'All']:
            poly_degree = st.slider(
                "Polynomial Degree",
                min_value=2,
                max_value=5,
                value=2,
                help="Higher degrees capture more complex trends but may overfit"
            )

        confidence_interval = st.checkbox(
            "Show Confidence Intervals",
            value=True,
            help="Display uncertainty ranges around forecasts"
        )

        st.markdown("---")

        # Display options
        st.markdown("### 📈 Display Options")
        show_growth = st.checkbox("Show Growth Rates", value=True)
        show_metrics = st.checkbox("Show Model Metrics", value=True)

        st.markdown("---")
        st.markdown("""
        <div style="font-size: 0.8rem; color: #666;">
        <b>Models Explained:</b><br>
        • <b>Linear:</b> Straight-line trend<br>
        • <b>Polynomial:</b> Curved trend (degree 2-5)<br>
        • <b>Exponential:</b> Accelerating growth<br>
        • <b>Logarithmic:</b> Decelerating growth<br>
        • <b>All:</b> Compare all models
        </div>
        """, unsafe_allow_html=True)

    # Data input section
    df = None

    if input_method == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload your market data CSV",
            type=['csv'],
            help="CSV should have columns: Year, Market_Size (optional: Growth_Rate)"
        )
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.success("✅ Data loaded successfully!")
        else:
            st.info("👆 Please upload a CSV file or switch to another input method")
            return

    elif input_method == "Manual Entry":
        st.markdown("### ✏️ Manual Data Entry")

        col1, col2 = st.columns(2)
        with col1:
            start_year = st.number_input("Start Year", min_value=1990, max_value=2026, value=2015)
        with col2:
            num_years = st.number_input("Number of Years", min_value=3, max_value=50, value=10)

        st.markdown("Enter market size values for each year:")

        data = []
        cols = st.columns(min(num_years, 5))
        for i in range(num_years):
            col_idx = i % 5
            with cols[col_idx]:
                year = start_year + i
                value = st.number_input(f"Year {year}", min_value=0.0, value=100.0 + i*20, key=f"year_{year}")
                data.append({'Year': year, 'Market_Size': value})

        df = pd.DataFrame(data)
        df['Growth_Rate'] = [0] + [round((df['Market_Size'].iloc[i] - df['Market_Size'].iloc[i-1]) / 
                                          df['Market_Size'].iloc[i-1] * 100, 2) 
                                   for i in range(1, len(df))]

        if st.button("📊 Analyze & Forecast", type="primary"):
            pass  # Continue to analysis
        else:
            return

    else:  # Sample Data
        df = generate_sample_data()
        st.info("📌 Using sample data. Switch to 'Upload CSV' or 'Manual Entry' to use your own data.")

    # Validate data
    if df is not None:
        required_cols = ['Year', 'Market_Size']
        if not all(col in df.columns for col in required_cols):
            st.error("❌ Data must contain 'Year' and 'Market_Size' columns!")
            return

        df = df.sort_values('Year').reset_index(drop=True)

        # Ensure Growth_Rate column exists
        if 'Growth_Rate' not in df.columns:
            df['Growth_Rate'] = [0] + [round((df['Market_Size'].iloc[i] - df['Market_Size'].iloc[i-1]) / 
                                              df['Market_Size'].iloc[i-1] * 100, 2) 
                                       for i in range(1, len(df))]

        # Display data overview
        st.markdown("---")

        # Key metrics cards
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(df)}</div>
                <div class="metric-label">Historical Years</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            latest_size = df['Market_Size'].iloc[-1]
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{latest_size:,.1f}</div>
                <div class="metric-label">Latest Market Size</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            cagr = ((df['Market_Size'].iloc[-1] / df['Market_Size'].iloc[0]) ** (1/(len(df)-1)) - 1) * 100
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{cagr:.1f}%</div>
                <div class="metric-label">Historical CAGR</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            avg_growth = df['Growth_Rate'][1:].mean()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_growth:.1f}%</div>
                <div class="metric-label">Avg. Annual Growth</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Trend & Forecast", "📊 Model Analysis", "📋 Data & Forecast Table", "💾 Export"])

        with tab1:
            st.markdown("### Market Size Trend & Forecast")

            # Fit models and generate forecast
            models, X, y = fit_models(df, model_type, poly_degree)
            future_years, forecasts = generate_forecast(models, df['Year'].max(), forecast_years, model_type, poly_degree)

            # Create and display chart
            selected_for_chart = model_type if model_type != 'All' else 'All'
            fig = create_trend_chart(df, future_years, forecasts, selected_for_chart)
            st.plotly_chart(fig, use_container_width=True)

            # Summary insights
            st.markdown("#### 🔍 Key Insights")

            last_hist = df['Market_Size'].iloc[-1]

            if model_type == 'All':
                for m_name, f_vals in forecasts.items():
                    final_val = f_vals[-1]
                    total_growth = ((final_val - last_hist) / last_hist) * 100
                    cagr_forecast = ((final_val / last_hist) ** (1/forecast_years) - 1) * 100

                    st.markdown(f"""
                    <div class="info-box">
                    <b>{m_name} Model:</b> By {future_years[-1]}, market size is forecasted to reach 
                    <b>{final_val:,.2f}</b> ({total_growth:+.1f}% total growth, {cagr_forecast:.1f}% CAGR).
                    </div>
                    """, unsafe_allow_html=True)
            else:
                forecast_vals = list(forecasts.values())[0]
                final_val = forecast_vals[-1]
                total_growth = ((final_val - last_hist) / last_hist) * 100
                cagr_forecast = ((final_val / last_hist) ** (1/forecast_years) - 1) * 100

                st.markdown(f"""
                <div class="info-box">
                <b>Forecast Summary ({model_type} Model):</b> By {future_years[-1]}, market size is forecasted to reach 
                <b>{final_val:,.2f}</b> from current <b>{last_hist:,.2f}</b>. 
                This represents a <b>{total_growth:+.1f}%</b> total growth over {forecast_years} years 
                ({cagr_forecast:.1f}% CAGR).
                </div>
                """, unsafe_allow_html=True)

        with tab2:
            st.markdown("### Model Performance Analysis")

            if model_type == 'All':
                # Show comparison chart
                fig_comp = create_comparison_chart(df, models, X, y)
                st.plotly_chart(fig_comp, use_container_width=True)

            # Metrics table
            if show_metrics:
                st.markdown("#### Model Accuracy Metrics (Historical Fit)")

                metrics_data = []
                for name, model in models.items():
                    if name == 'Polynomial':
                        poly_reg, poly_features = model
                        X_poly = poly_features.transform(X)
                        y_pred = poly_reg.predict(X_poly)
                    elif name == 'Exponential':
                        y_pred = np.exp(model.predict(X))
                    elif name == 'Logarithmic':
                        safe_log_X = np.where(X.flatten() > 0, np.log(X.flatten()), 0).reshape(-1, 1)
                        y_pred = model.predict(safe_log_X)
                    else:
                        y_pred = model.predict(X)

                    metrics = calculate_metrics(y, y_pred)
                    metrics['Model'] = name
                    metrics_data.append(metrics)

                metrics_df = pd.DataFrame(metrics_data)
                metrics_df = metrics_df[['Model', 'R²', 'MAE', 'RMSE', 'MAPE']]

                # Highlight best model
                best_r2_idx = metrics_df['R²'].idxmax()

                st.dataframe(
                    metrics_df.style.apply(
                        lambda x: ['background-color: #d4edda' if i == best_r2_idx else '' for i in range(len(x))],
                        axis=0
                    ),
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("""
                <div style="font-size: 0.85rem; color: #666; margin-top: -10px;">
                <b>R²</b> = Coefficient of Determination (higher is better, max 1.0)<br>
                <b>MAE</b> = Mean Absolute Error (lower is better)<br>
                <b>RMSE</b> = Root Mean Squared Error (lower is better)<br>
                <b>MAPE</b> = Mean Absolute Percentage Error (lower is better)<br>
                <span style="color: #155724;">Green row indicates best fit model based on R²</span>
                </div>
                """, unsafe_allow_html=True)

            # Trend analysis
            st.markdown("#### 📉 Trend Analysis")

            # Calculate trend direction
            recent_years = df.tail(min(5, len(df)))
            recent_growth = recent_years['Growth_Rate'][1:].mean()

            if recent_growth > 10:
                trend_desc = "🔥 **Strong Growth Phase** - Market is experiencing rapid expansion"
            elif recent_growth > 5:
                trend_desc = "📈 **Steady Growth** - Market is growing at a healthy pace"
            elif recent_growth > 0:
                trend_desc = "🟡 **Slow Growth** - Market is growing but momentum is slowing"
            else:
                trend_desc = "📉 **Declining/Flat** - Market is contracting or stagnant"

            st.markdown(f"""
            <div class="info-box">
            {trend_desc}<br><br>
            <b>Volatility:</b> {df['Growth_Rate'][1:].std():.2f}% standard deviation in growth rates<br>
            <b>Best Year:</b> {df.loc[df['Growth_Rate'].idxmax(), 'Year']} ({df['Growth_Rate'].max():.2f}% growth)<br>
            <b>Worst Year:</b> {df.loc[df['Growth_Rate'].idxmin(), 'Year']} ({df['Growth_Rate'].min():.2f}% growth)
            </div>
            """, unsafe_allow_html=True)

        with tab3:
            st.markdown("### Historical Data & Forecast Table")

            # Combine historical and forecast data
            hist_df = df.copy()
            hist_df['Type'] = 'Historical'
            hist_df['Forecast'] = '-'

            if model_type == 'All':
                # Create forecast dataframe with all models
                forecast_rows = []
                for year in future_years:
                    row = {'Year': year, 'Type': 'Forecast'}
                    for m_name, f_vals in forecasts.items():
                        idx = future_years.index(year)
                        row[f'{m_name}_Forecast'] = round(f_vals[idx], 2)
                    forecast_rows.append(row)

                forecast_df = pd.DataFrame(forecast_rows)

                # Display side by side
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Historical Data**")
                    st.dataframe(hist_df[['Year', 'Market_Size', 'Growth_Rate']], 
                                use_container_width=True, hide_index=True)

                with col2:
                    st.markdown("**Forecast Data (All Models)**")
                    st.dataframe(forecast_df, use_container_width=True, hide_index=True)
            else:
                forecast_vals = list(forecasts.values())[0]
                forecast_df = pd.DataFrame({
                    'Year': future_years,
                    'Market_Size': [round(v, 2) for v in forecast_vals],
                    'Growth_Rate': [0] + [round((forecast_vals[i] - forecast_vals[i-1]) / forecast_vals[i-1] * 100, 2) 
                                           for i in range(1, len(forecast_vals))],
                    'Type': ['Forecast'] * len(future_years)
                })

                combined = pd.concat([hist_df[['Year', 'Market_Size', 'Growth_Rate', 'Type']], 
                                     forecast_df], ignore_index=True)

                # Style the table
                def highlight_forecast(row):
                    if row['Type'] == 'Forecast':
                        return ['background-color: #fff3cd'] * len(row)
                    return [''] * len(row)

                st.dataframe(
                    combined.style.apply(highlight_forecast, axis=1),
                    use_container_width=True,
                    hide_index=True
                )

                # Summary statistics
                st.markdown("#### Forecast Summary Statistics")
                summary_stats = {
                    'Metric': [
                        'Forecast Start Year',
                        'Forecast End Year',
                        'Starting Market Size',
                        'Ending Market Size',
                        'Total Growth',
                        'CAGR',
                        'Average Annual Growth',
                        'Highest Forecast Year',
                        'Lowest Forecast Year'
                    ],
                    'Value': [
                        future_years[0],
                        future_years[-1],
                        f"{forecast_vals[0]:,.2f}",
                        f"{forecast_vals[-1]:,.2f}",
                        f"{((forecast_vals[-1] - forecast_vals[0]) / forecast_vals[0] * 100):.2f}%",
                        f"{((forecast_vals[-1] / forecast_vals[0]) ** (1/forecast_years) - 1) * 100:.2f}%",
                        f"{np.mean([((forecast_vals[i] - forecast_vals[i-1]) / forecast_vals[i-1] * 100) for i in range(1, len(forecast_vals))]):.2f}%",
                        future_years[np.argmax(forecast_vals)],
                        future_years[np.argmin(forecast_vals)]
                    ]
                }
                st.dataframe(pd.DataFrame(summary_stats), use_container_width=True, hide_index=True)

        with tab4:
            st.markdown("### 💾 Export Data")

            # Prepare export data
            if model_type == 'All':
                export_rows = []
                for _, row in df.iterrows():
                    export_rows.append({
                        'Year': row['Year'],
                        'Market_Size': row['Market_Size'],
                        'Growth_Rate': row['Growth_Rate'],
                        'Type': 'Historical'
                    })

                for i, year in enumerate(future_years):
                    row = {'Year': year, 'Type': 'Forecast'}
                    for m_name, f_vals in forecasts.items():
                        row[f'{m_name}_Forecast'] = round(f_vals[i], 2)
                    export_rows.append(row)

                export_df = pd.DataFrame(export_rows)
            else:
                forecast_vals = list(forecasts.values())[0]
                forecast_df = pd.DataFrame({
                    'Year': future_years,
                    'Market_Size': forecast_vals,
                    'Growth_Rate': [0] + [((forecast_vals[i] - forecast_vals[i-1]) / forecast_vals[i-1] * 100) 
                                           for i in range(1, len(forecast_vals))],
                    'Type': ['Forecast'] * len(future_years)
                })
                export_df = pd.concat([df[['Year', 'Market_Size', 'Growth_Rate']].assign(Type='Historical'),
                                      forecast_df], ignore_index=True)

            # CSV download
            csv = export_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Forecast as CSV",
                data=csv,
                file_name=f"market_forecast_{df['Year'].max()}_to_{future_years[-1]}.csv",
                mime="text/csv",
                use_container_width=True
            )

            # Excel download
            try:
                import io
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    export_df.to_excel(writer, sheet_name='Forecast', index=False)

                    # Add model metrics sheet
                    if model_type == 'All':
                        metrics_data = []
                        for name, model in models.items():
                            if name == 'Polynomial':
                                poly_reg, poly_features = model
                                X_poly = poly_features.transform(X)
                                y_pred = poly_reg.predict(X_poly)
                            elif name == 'Exponential':
                                y_pred = np.exp(model.predict(X))
                            elif name == 'Logarithmic':
                                safe_log_X = np.where(X.flatten() > 0, np.log(X.flatten()), 0).reshape(-1, 1)
                                y_pred = model.predict(safe_log_X)
                            else:
                                y_pred = model.predict(X)

                            metrics = calculate_metrics(y, y_pred)
                            metrics['Model'] = name
                            metrics_data.append(metrics)

                        metrics_df = pd.DataFrame(metrics_data)
                        metrics_df.to_excel(writer, sheet_name='Model Metrics', index=False)

                st.download_button(
                    label="📥 Download as Excel (with Metrics)",
                    data=buffer.getvalue(),
                    file_name=f"market_forecast_{df['Year'].max()}_to_{future_years[-1]}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            except ImportError:
                st.info("Install `openpyxl` for Excel export capability")

            st.markdown("---")
            st.markdown("#### 📋 Python Code Snippet")

            # Generate reusable Python code
            code_snippet = f"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Load your data
df = pd.read_csv('your_data.csv')
X = df['Year'].values.reshape(-1, 1)
y = df['Market_Size'].values

# Fit {model_type} model
{"poly_features = PolynomialFeatures(degree=" + str(poly_degree) + ")\nX_poly = poly_features.fit_transform(X)\nmodel = LinearRegression()\nmodel.fit(X_poly, y)" if model_type == 'Polynomial' else "model = LinearRegression()\nmodel.fit(X, y)" if model_type == 'Linear' else "log_y = np.log(y)\nmodel = LinearRegression()\nmodel.fit(X, log_y)" if model_type == 'Exponential' else "log_X = np.log(X)\nmodel = LinearRegression()\nmodel.fit(log_X, y)"}

# Forecast next {forecast_years} years
future_years = np.array(range({df['Year'].max() + 1}, {df['Year'].max() + forecast_years + 1})).reshape(-1, 1)
{"future_X = poly_features.transform(future_years)\nforecast = model.predict(future_X)" if model_type == 'Polynomial' else "forecast = model.predict(future_years)" if model_type == 'Linear' else "log_pred = model.predict(future_years)\nforecast = np.exp(log_pred)" if model_type == 'Exponential' else "log_future = np.log(future_years)\nforecast = model.predict(log_future)"}

print("Forecasted values:", forecast)
"""

            st.code(code_snippet, language='python')
            st.caption("Copy this code to reuse the forecast model in your own scripts")


if __name__ == "__main__":
    main()
