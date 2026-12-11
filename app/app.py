import streamlit as st
import pandas as pd
import joblib
import json
import plotly.express as px
import sys

from pathlib import Path

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advanced_forecasting import (
    load_forecasting_resources,
    generate_forecast
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SupplySense AI | Intelligence Platform",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROFESSIONAL DARK THEME
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #08111f;
    --card: #122238;
    --border: #263d58;
    --primary: #4da3ff;
    --secondary: #38d5c5;
    --text: #edf4ff;
    --muted: #91a5bd;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: radial-gradient(
        circle at 80% 0%,
        #142b46 0%,
        #08111f 42%
    );
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(8,17,31,0.85);
}

[data-testid="stSidebar"] {
    background: #0b1728;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--text) !important;
}

p {
    color: #b4c5d9;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #172b43,
        #102036
    );
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        110deg,
        #216ac1,
        #168f98
    );
    color: white;
    border: 1px solid #347ac1;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #75c9ff;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

hr {
    border-color: var(--border);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING FUNCTIONS
# --------------------------------------------------

@st.cache_data
def load_data():

    file_path = PROJECT_ROOT / "data/processed/processed_sales.csv"

    data = pd.read_csv(file_path)

    data["date"] = pd.to_datetime(data["date"])

    return data


@st.cache_resource
def load_model():

    model_path = PROJECT_ROOT / "models/random_forest_model.pkl"

    return joblib.load(model_path)


@st.cache_data
def load_advanced_metrics():

    metrics_path = PROJECT_ROOT / "reports/advanced_model_metrics.json"

    if not metrics_path.exists():
        return None

    with open(metrics_path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_advanced_predictions():

    predictions_path = (
        PROJECT_ROOT / "reports/advanced_model_predictions.csv"
    )

    if not predictions_path.exists():
        return None

    predictions = pd.read_csv(predictions_path)

    predictions["date"] = pd.to_datetime(predictions["date"])

    return predictions


# --------------------------------------------------
# LOAD PROJECT RESOURCES
# --------------------------------------------------

try:

    data = load_data()
    model = load_model()

except Exception as error:

    st.error(f"Unable to load project files: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("# 📦 SupplySense AI")

st.sidebar.caption(
    "Predictive Supply Chain Intelligence"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Demand Forecasting",
        "Advanced Forecasting",
        "Store & Product Analytics",
        "Data Explorer",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Dashboard Filters")

stores = sorted(data["store"].unique())

items = sorted(data["item"].unique())

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    stores,
    default=stores
)

selected_items = st.sidebar.multiselect(
    "Select Products",
    items,
    default=items
)

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(
        data["date"].min().date(),
        data["date"].max().date()
    ),
    min_value=data["date"].min().date(),
    max_value=data["date"].max().date()
)

if not selected_stores or not selected_items:

    st.warning("Please select at least one store and one product.")

    st.stop()


if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:

    st.info("Please select both a start date and an end date.")

    st.stop()


start_date, end_date = date_range

if start_date > end_date:

    st.error("Start date cannot be after end date.")

    st.stop()


filtered_data = data[
    (data["store"].isin(selected_stores)) &
    (data["item"].isin(selected_items)) &
    (data["date"] >= pd.Timestamp(start_date)) &
    (data["date"] <= pd.Timestamp(end_date))
].copy()


if filtered_data.empty:

    st.warning("No sales records found for the selected filters.")

    st.stop()


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    """
    <div style="
        color: #65d9d0;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 3px;
    ">
        SUPPLY CHAIN INTELLIGENCE PLATFORM
    </div>

    <h1 style="
        color: white;
        font-size: 36px;
        margin-top: 10px;
        margin-bottom: 5px;
    ">
        SupplySense AI
    </h1>

    <p style="
        color: #c0d5e9;
        font-size: 15px;
    ">
        Predictive Supply Chain Intelligence and Demand Optimization
    </p>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 1. EXECUTIVE OVERVIEW
# ==================================================

if page == "Executive Overview":

    st.title("Executive Overview")

    st.write(
        "Monitor sales performance and understand "
        "business demand across stores and products."
    )

    total_sales = filtered_data["sales"].sum()

    average_sales = filtered_data["sales"].mean()

    total_stores = filtered_data["store"].nunique()

    total_products = filtered_data["item"].nunique()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"{total_sales:,.0f} units"
    )

    col2.metric(
        "Average Daily Record Sales",
        f"{average_sales:.1f}"
    )

    col3.metric(
        "Active Stores",
        total_stores
    )

    col4.metric(
        "Products",
        total_products
    )

    st.divider()

    # MONTHLY SALES

    st.subheader("Monthly Sales Performance")

    monthly_sales = (
        filtered_data
        .assign(
            month=filtered_data["date"].dt.to_period("M").astype(str)
        )
        .groupby("month", as_index=False)["sales"]
        .sum()
    )

    monthly_fig = px.line(
        monthly_sales,
        x="month",
        y="sales",
        markers=True,
        title="Monthly Sales Trend",
        labels={
            "month": "Month",
            "sales": "Total Sales"
        }
    )

    monthly_fig.update_layout(
        template="plotly_dark",
        height=420,
        hovermode="x unified"
    )

    st.plotly_chart(
        monthly_fig,
        width="stretch"
    )

    # STORE AND PRODUCT PERFORMANCE

    col1, col2 = st.columns(2)

    store_sales = (
        filtered_data.groupby(
            "store",
            as_index=False
        )["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )

    product_sales = (
        filtered_data.groupby(
            "item",
            as_index=False
        )["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )

    with col1:

        st.subheader("Sales by Store")

        store_fig = px.bar(
            store_sales,
            x="store",
            y="sales",
            color="sales",
            labels={
                "store": "Store",
                "sales": "Total Sales"
            }
        )

        store_fig.update_layout(
            template="plotly_dark",
            height=380
        )

        st.plotly_chart(
            store_fig,
            width="stretch"
        )

    with col2:

        st.subheader("Top 10 Products")

        top_products = product_sales.head(10)

        product_fig = px.bar(
            top_products,
            x="sales",
            y="item",
            orientation="h",
            labels={
                "item": "Product",
                "sales": "Total Sales"
            }
        )

        product_fig.update_layout(
            template="plotly_dark",
            height=380,
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            product_fig,
            width="stretch"
        )

    # RECENT RECORDS

    st.subheader("Recent Sales Records")

    recent_data = filtered_data.sort_values(
        "date",
        ascending=False
    ).head(10)

    st.dataframe(
        recent_data,
        width="stretch",
        hide_index=True
    )

    csv_data = filtered_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Sales Data",
        data=csv_data,
        file_name="supplysense_sales_data.csv",
        mime="text/csv"
    )


# ==================================================
# 2. BASIC DEMAND FORECASTING
# ==================================================

elif page == "Demand Forecasting":

    st.title("AI Demand Forecasting")

    st.write(
        "Predict expected product demand for a selected "
        "store and forecast date."
    )

    col1, col2 = st.columns(2)

    with col1:

        store_id = st.selectbox(
            "Select Store",
            stores
        )

    with col2:

        item_id = st.selectbox(
            "Select Product",
            items
        )

    prediction_date = st.date_input(
        "Select Forecast Date",
        value=pd.Timestamp.today().date()
    )

    if st.button(
        "Generate Demand Prediction",
        width="stretch"
    ):

        prediction_input = pd.DataFrame([{
            "store": store_id,
            "item": item_id,
            "year": prediction_date.year,
            "month": prediction_date.month,
            "day": prediction_date.day,
            "day_of_week": prediction_date.weekday(),
            "week_of_year": prediction_date.isocalendar().week,
            "quarter": (prediction_date.month - 1) // 3 + 1,
            "is_weekend": int(prediction_date.weekday() >= 5)
        }])

        try:

            prediction = model.predict(prediction_input)[0]

            st.success(
                "Demand prediction generated successfully!"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Demand",
                f"{prediction:.0f} units"
            )

            col2.metric(
                "Forecast Date",
                prediction_date.strftime("%d %B %Y")
            )

            st.info(
                "This is a point prediction from the original "
                "Random Forest model. It is not a prediction "
                "interval or an aggregated multi-day forecast."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==================================================
# 3. ADVANCED FORECASTING
# ==================================================

elif page == "Advanced Forecasting":

    st.title("Advanced AI Demand Forecasting")

    st.write(
        "Generate 7-day, 30-day or 90-day demand forecasts "
        "using historical sales patterns and lag features."
    )

    forecast_period = st.selectbox(
        "Forecast Period",
        [7, 30, 90],
        format_func=lambda days: f"{days}-Day Forecast"
    )

    if st.button(
        "Generate Forecast",
        width="stretch"
    ):

        with st.spinner("Generating demand forecasts..."):

            try:

                forecast_data, advanced_model = (
                    load_forecasting_resources()
                )

                forecast_data = forecast_data[
                    forecast_data["store"].isin(selected_stores)
                    & forecast_data["item"].isin(selected_items)
                ].copy()

                if forecast_data.empty:

                    st.warning(
                        "No historical records are available "
                        "for the selected filters."
                    )

                else:

                    forecast = generate_forecast(
                        forecast_data,
                        advanced_model,
                        forecast_period
                    )

                    if forecast.empty:

                        st.warning(
                            "The forecasting model did not return predictions."
                        )

                    else:

                        total_forecast = forecast[
                            "predicted_sales"
                        ].sum()

                        daily_forecast = (
                            forecast.groupby(
                                "date",
                                as_index=False
                            )["predicted_sales"]
                            .sum()
                        )

                        store_forecast = (
                            forecast.groupby(
                                "store",
                                as_index=False
                            )["predicted_sales"]
                            .sum()
                        )

                        product_forecast = (
                            forecast.groupby(
                                "item",
                                as_index=False
                            )["predicted_sales"]
                            .sum()
                            .sort_values(
                                "predicted_sales",
                                ascending=False
                            )
                        )

                        # FORECAST KPIs

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Forecast Horizon",
                            f"{forecast_period} days"
                        )

                        col2.metric(
                            "Total Predicted Demand",
                            f"{total_forecast:,.0f} units"
                        )

                        col3.metric(
                            "Store-Product Pairs",
                            f"{forecast.groupby(['store', 'item']).ngroups:,}"
                        )

                        st.divider()

                        # DAILY FORECAST

                        st.subheader("Daily Demand Forecast")

                        daily_fig = px.line(
                            daily_forecast,
                            x="date",
                            y="predicted_sales",
                            markers=True,
                            labels={
                                "date": "Forecast Date",
                                "predicted_sales": "Predicted Sales"
                            }
                        )

                        daily_fig.update_layout(
                            template="plotly_dark",
                            height=420,
                            hovermode="x unified"
                        )

                        st.plotly_chart(
                            daily_fig,
                            width="stretch"
                        )

                        # STORE AND PRODUCT FORECAST

                        left, right = st.columns(2)

                        with left:

                            st.subheader("Forecast by Store")

                            store_fig = px.bar(
                                store_forecast,
                                x="store",
                                y="predicted_sales",
                                labels={
                                    "store": "Store",
                                    "predicted_sales": "Predicted Sales"
                                }
                            )

                            store_fig.update_layout(
                                template="plotly_dark"
                            )

                            st.plotly_chart(
                                store_fig,
                                width="stretch"
                            )

                        with right:

                            st.subheader("Top Products by Forecast Demand")

                            top_products = product_forecast.head(10)

                            product_fig = px.bar(
                                top_products,
                                x="predicted_sales",
                                y="item",
                                orientation="h",
                                labels={
                                    "item": "Product",
                                    "predicted_sales": "Predicted Sales"
                                }
                            )

                            product_fig.update_layout(
                                template="plotly_dark",
                                yaxis={
                                    "categoryorder": "total ascending"
                                }
                            )

                            st.plotly_chart(
                                product_fig,
                                width="stretch"
                            )

                        # FORECAST TABLE

                        st.subheader("Forecast Details")

                        st.dataframe(
                            forecast.sort_values(
                                ["date", "store", "item"]
                            ),
                            width="stretch",
                            hide_index=True
                        )

                        # DOWNLOAD

                        csv_data = forecast.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Forecast CSV",
                            data=csv_data,
                            file_name=(
                                f"supplysense_{forecast_period}_day_forecast.csv"
                            ),
                            mime="text/csv"
                        )

                        st.info(
                            "These are recursive model forecasts. "
                            "Predictions from earlier forecast days "
                            "are used as historical inputs for later days. "
                            "Forecast uncertainty is not currently calculated."
                        )

            except FileNotFoundError as error:

                st.error(
                    f"Required forecasting file not found: {error}. "
                    "Check that the advanced model has been trained."
                )

            except Exception as error:

                st.error(
                    f"Forecast generation failed: {error}"
                )


# ==================================================
# 4. STORE AND PRODUCT ANALYTICS
# ==================================================

elif page == "Store & Product Analytics":

    st.title("Store & Product Intelligence")

    col1, col2 = st.columns(2)

    store_sales = (
        filtered_data.groupby(
            "store",
            as_index=False
        )["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )

    product_sales = (
        filtered_data.groupby(
            "item",
            as_index=False
        )["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )

    with col1:

        st.subheader("Store Performance")

        store_fig = px.bar(
            store_sales,
            x="store",
            y="sales",
            color="sales",
            title="Sales by Store",
            labels={
                "store": "Store",
                "sales": "Total Sales"
            }
        )

        store_fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            store_fig,
            width="stretch"
        )

    with col2:

        st.subheader("Product Performance")

        product_fig = px.bar(
            product_sales,
            x="item",
            y="sales",
            color="sales",
            title="Sales by Product",
            labels={
                "item": "Product",
                "sales": "Total Sales"
            }
        )

        product_fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            product_fig,
            width="stretch"
        )

    st.subheader("Top 10 Products")

    top_products = product_sales.head(10)

    top_fig = px.bar(
        top_products,
        x="sales",
        y="item",
        orientation="h",
        title="Top 10 Products by Sales"
    )

    top_fig.update_layout(
        template="plotly_dark",
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(
        top_fig,
        width="stretch"
    )


# ==================================================
# 5. DATA EXPLORER
# ==================================================

elif page == "Data Explorer":

    st.title("Sales Data Explorer")

    st.write(
        "Explore the historical sales dataset "
        "using the selected filters."
    )

    search_store = st.selectbox(
        "Filter by Store",
        ["All"] + [str(x) for x in selected_stores]
    )

    search_item = st.selectbox(
        "Filter by Product",
        ["All"] + [str(x) for x in selected_items]
    )

    explorer_data = filtered_data.copy()

    if search_store != "All":

        explorer_data = explorer_data[
            explorer_data["store"] == int(search_store)
        ]

    if search_item != "All":

        explorer_data = explorer_data[
            explorer_data["item"] == int(search_item)
        ]

    st.metric(
        "Matching Records",
        f"{len(explorer_data):,}"
    )

    st.dataframe(
        explorer_data,
        width="stretch",
        hide_index=True
    )

    csv_data = explorer_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Filtered Data",
        data=csv_data,
        file_name="supplysense_filtered_sales.csv",
        mime="text/csv"
    )


# ==================================================
# 6. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("Model Performance & Monitoring")

    st.write(
        "Compare the original Random Forest model "
        "with the advanced lag-feature model."
    )

    # ORIGINAL MODEL METRICS

    st.subheader("Original Random Forest")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Absolute Error (MAE)",
        "10.89"
    )

    col2.metric(
        "Root Mean Squared Error (RMSE)",
        "16.30"
    )

    col3.metric(
        "Model",
        "Random Forest"
    )

    st.divider()

    # ADVANCED MODEL METRICS

    st.subheader("Advanced Random Forest Evaluation")

    try:

        advanced_metrics = load_advanced_metrics()

        advanced_predictions = load_advanced_predictions()

        if advanced_metrics is None:

            st.warning(
                "Advanced model metrics were not found. "
                "Run the advanced model training script first."
            )

        else:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Mean Absolute Error (MAE)",
                f"{advanced_metrics['mae']:.4f}"
            )

            col2.metric(
                "Root Mean Squared Error (RMSE)",
                f"{advanced_metrics['rmse']:.4f}"
            )

            col3.metric(
                "R² Score",
                f"{advanced_metrics['r2']:.4f}"
            )

            st.caption(
                f"Training records: "
                f"{advanced_metrics.get('training_records', 'N/A'):,} "
                f"| Testing records: "
                f"{advanced_metrics.get('testing_records', 'N/A'):,} "
                f"| Split date: "
                f"{advanced_metrics.get('split_date', 'N/A')}"
            )

            # MODEL COMPARISON

            st.subheader("Original vs Advanced Model")

            comparison = pd.DataFrame({
                "Metric": ["MAE", "RMSE"],
                "Original Random Forest": [10.8863, 16.2990],
                "Advanced Random Forest": [
                    advanced_metrics["mae"],
                    advanced_metrics["rmse"]
                ]
            })

            comparison_long = comparison.melt(
                id_vars="Metric",
                var_name="Model",
                value_name="Error"
            )

            comparison_fig = px.bar(
                comparison_long,
                x="Metric",
                y="Error",
                color="Model",
                barmode="group",
                title="Error Metric Comparison (lower is better)"
            )

            comparison_fig.update_layout(
                template="plotly_dark",
                height=400
            )

            st.plotly_chart(
                comparison_fig,
                width="stretch"
            )

            # ACTUAL VS PREDICTED

            st.subheader("Actual vs Predicted Sales")

            if advanced_predictions is None:

                st.warning(
                    "Advanced predictions CSV was not found."
                )

            elif advanced_predictions.empty:

                st.warning(
                    "The advanced predictions file is empty."
                )

            else:

                required_columns = {
                    "actual_sales",
                    "predicted_sales",
                    "date",
                    "store",
                    "item"
                }

                missing_columns = (
                    required_columns -
                    set(advanced_predictions.columns)
                )

                if missing_columns:

                    st.warning(
                        f"Missing prediction columns: {sorted(missing_columns)}"
                    )

                else:

                    plot_data = advanced_predictions[
                        ["actual_sales", "predicted_sales"]
                    ].dropna()

                    if len(plot_data) > 5000:

                        plot_data = plot_data.sample(
                            n=5000,
                            random_state=42
                        )

                    if not plot_data.empty:

                        actual_fig = px.scatter(
                            plot_data,
                            x="actual_sales",
                            y="predicted_sales",
                            opacity=0.45,
                            title="Actual Sales vs Predicted Sales",
                            labels={
                                "actual_sales": "Actual Sales",
                                "predicted_sales": "Predicted Sales"
                            }
                        )

                        min_value = float(
                            min(
                                plot_data["actual_sales"].min(),
                                plot_data["predicted_sales"].min()
                            )
                        )

                        max_value = float(
                            max(
                                plot_data["actual_sales"].max(),
                                plot_data["predicted_sales"].max()
                            )
                        )

                        actual_fig.add_shape(
                            type="line",
                            x0=min_value,
                            y0=min_value,
                            x1=max_value,
                            y1=max_value,
                            line={
                                "dash": "dash",
                                "width": 2
                            }
                        )

                        actual_fig.update_layout(
                            template="plotly_dark",
                            height=500
                        )

                        st.plotly_chart(
                            actual_fig,
                            width="stretch"
                        )

                        st.caption(
                            "The dashed diagonal represents perfect predictions. "
                            "Points closer to this line indicate smaller errors."
                        )

                    with st.expander(
                        "View advanced evaluation prediction records"
                    ):

                        st.dataframe(
                            advanced_predictions.head(1000),
                            width="stretch",
                            hide_index=True
                        )

                    prediction_csv = advanced_predictions.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Actual vs Predicted CSV",
                        data=prediction_csv,
                        file_name="supplysense_advanced_model_predictions.csv",
                        mime="text/csv"
                    )

    except Exception as error:

        st.error(
            f"Unable to load advanced model evaluation: {error}"
        )

    st.divider()

    # ORIGINAL MODEL INFORMATION

    st.subheader("Original Model Information")

    model_info = pd.DataFrame({
        "Parameter": [
            "Algorithm",
            "Number of Estimators",
            "Maximum Tree Depth",
            "Training Split",
            "Testing Split"
        ],
        "Value": [
            "Random Forest Regressor",
            "100",
            "15",
            "80%",
            "20%"
        ]
    })

    st.dataframe(
        model_info,
        width="stretch",
        hide_index=True
    )

    # FEATURE IMPORTANCE

    st.subheader("Original Model Feature Importance")

    if hasattr(model, "feature_importances_"):

        feature_names = [
            "store",
            "item",
            "year",
            "month",
            "day",
            "day_of_week",
            "week_of_year",
            "quarter",
            "is_weekend"
        ]

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        )

        importance_fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance"
        )

        importance_fig.update_layout(
            template="plotly_dark",
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            importance_fig,
            width="stretch"
        )

    st.info(
        "Evaluation note: the advanced model's saved test metrics "
        "are based on one-step-ahead predictions using historical "
        "actual sales for lag features. They should not be interpreted "
        "as measured accuracy for recursive 7-, 30- or 90-day forecasts. "
        "Feature importance does not establish causation."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "SupplySense AI | Predictive Supply Chain Intelligence | "
    "Machine Learning + MLOps"
)