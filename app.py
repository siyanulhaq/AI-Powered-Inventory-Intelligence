import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Inventory Intelligence",
    page_icon="📦",
    layout="wide"
)

# Load model and data
# Load model and features safely
try:
    model = joblib.load("models/extra_trees_model.pkl")
    features = joblib.load("models/model_features.pkl")

except FileNotFoundError:
    st.error("Required model files are missing. Please check the models folder.")
    st.stop()

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

try:
    inventory_data = pd.read_csv(
        "reports/inventory_intelligence_report.csv",
        index_col=0
    )

    future_forecasts = pd.read_csv(
        "reports/future_forecasts.csv"
    )

except FileNotFoundError:
    st.error("Required report files are missing from the reports folder.")
    st.stop()

except Exception as e:
    st.error(f"Error loading report files: {e}")
    st.stop()

# Check for empty datasets
if inventory_data.empty:
    st.error("Inventory report contains no data.")
    st.stop()

if future_forecasts.empty:
    st.error("Forecast report contains no data.")
    st.stop()

# Validate inventory report columns
required_columns = [
    "Average_Daily_Demand",
    "Current_Stock",
    "Days_of_Inventory",
    "Inventory_Status",
    "Stockout_Risk",
    "Reorder_Quantity",
    "Safety_Stock"
]

missing_columns = [
    col for col in required_columns
    if col not in inventory_data.columns
]

if missing_columns:
    st.error(
        f"Inventory report is missing columns: {missing_columns}"
    )
    st.stop()

# Validate forecast columns
required_forecast_columns = [
    "date",
    "store_id",
    "predicted_sales"
]

missing_forecast_columns = [
    col for col in required_forecast_columns
    if col not in future_forecasts.columns
]

if missing_forecast_columns:
    st.error(
        f"Forecast file is missing columns: {missing_forecast_columns}"
    )
    st.stop()

try:
    future_forecasts["date"] = pd.to_datetime(
        future_forecasts["date"],
        errors="raise"
    )

except Exception as e:
    st.error(f"Invalid dates found in forecast data: {e}")
    st.stop()

# Validate predicted sales values
if (
    future_forecasts["predicted_sales"].isna().any()
    or (future_forecasts["predicted_sales"] < 0).any()
):
    st.error("Forecast data contains missing or negative sales values.")
    st.stop()

# Validate inventory numerical values
numeric_columns = [
    "Average_Daily_Demand",
    "Current_Stock",
    "Days_of_Inventory",
    "Reorder_Quantity",
    "Safety_Stock"
]

if inventory_data[numeric_columns].isna().any().any():
    st.error("Inventory data contains missing numerical values.")
    st.stop()

if (inventory_data[numeric_columns] < 0).any().any():
    st.error("Inventory data contains negative numerical values.")
    st.stop()

# Validate duplicate forecast records
if future_forecasts.duplicated(
    subset=["date", "store_id"]
).any():
    st.error("Duplicate forecast records found.")
    st.stop()

# Validate forecast store IDs
if future_forecasts["store_id"].isna().any():
    st.error("Forecast data contains missing store IDs.")
    st.stop()

if future_forecasts["store_id"].astype(str).str.strip().eq("").any():
    st.error("Forecast data contains empty store IDs.")
    st.stop()

# Validate inventory store IDs
if inventory_data.index.isna().any():
    st.error("Inventory data contains missing store IDs.")
    st.stop()

if (inventory_data.index.astype(str).str.strip() == "").any():
    st.error("Inventory data contains empty store IDs.")
    st.stop()

# Validate duplicate inventory store IDs
if inventory_data.index.duplicated().any():
    st.error("Duplicate store IDs found in inventory data.")
    st.stop()

# Validate forecast dates
if future_forecasts["date"].isna().any():
    st.error("Forecast data contains missing dates.")
    st.stop()

# Validate infinite numerical values
if not np.isfinite(
    inventory_data[numeric_columns].to_numpy()
).all():
    st.error("Inventory data contains infinite values.")
    st.stop()

if not np.isfinite(
    future_forecasts["predicted_sales"].to_numpy()
).all():
    st.error("Forecast data contains infinite values.")
    st.stop()

# Check forecast coverage for each store
forecast_counts = future_forecasts.groupby("store_id")["date"].nunique()

if (forecast_counts != 7).any():
    st.error("Each store must have exactly 7 forecast dates.")
    st.stop()

# Validate forecast date range
expected_dates = pd.date_range(
    start=future_forecasts["date"].min(),
    periods=7,
    freq="D"
)

actual_dates = sorted(future_forecasts["date"].unique())

if list(expected_dates) != actual_dates:
    st.error("Forecast dates must cover 7 consecutive days.")
    st.stop()

# Check that inventory and forecast contain the same stores
inventory_stores = set(inventory_data.index.astype(str))
forecast_stores = set(future_forecasts["store_id"].astype(str))

if inventory_stores != forecast_stores:
    st.error("Inventory and forecast store IDs do not match.")
    st.stop()

# Validate reorder quantities
if (inventory_data["Reorder_Quantity"] < 0).any():
    st.error("Negative reorder quantities found.")
    st.stop()

# Validate safety stock values
if (inventory_data["Safety_Stock"] < 0).any():
    st.error("Negative safety stock values found.")
    st.stop()

# Validate days of inventory
if (inventory_data["Days_of_Inventory"] < 0).any():
    st.error("Negative days of inventory found.")
    st.stop()

# Validate average daily demand
if (inventory_data["Average_Daily_Demand"] <= 0).any():
    st.error("Average daily demand must be greater than zero.")
    st.stop()

# Validate current stock
if (inventory_data["Current_Stock"] < 0).any():
    st.error("Current stock cannot be negative.")
    st.stop()

# Validate forecast sales data type
if not pd.api.types.is_numeric_dtype(
    future_forecasts["predicted_sales"]
):
    st.error("Predicted sales must contain numerical values.")
    st.stop()

# Dashboard title
st.title("📦 AI-Powered Inventory Intelligence")
st.caption(
    "Demand Forecasting | Stockout Prevention | Reorder Optimization"
)

st.info("""
**Project Data Context**

- Dataset: Kaggle M5 Forecasting dataset.
- Historical data ends on: 24 April 2016.
- Forecast period: 25 April 2016 to 1 May 2016.
- Inventory and stock levels are simulated.
- Forecasts are retrospective predictions, not live demand forecasts.
""")

st.divider()

st.subheader("⚙️ How This System Works")

st.markdown("""
1. **Historical Sales Analysis:** Analyze past product sales.
2. **Feature Engineering:** Generate lag and rolling average features.
3. **Demand Forecasting:** Extra Trees predicts future demand.
4. **Safety Stock Calculation:** Estimate additional inventory requirements.
5. **Reorder Point:** Calculate when new stock should be ordered.
6. **Stockout Risk Analysis:** Identify stores at risk of running out of stock.
7. **Inventory Optimization:** Recommend reorder quantities.
""")

st.divider()

st.subheader("📊 Model Performance — Extra Trees")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "MAE",
        "12.48",
        help="Mean Absolute Error: average prediction error in sales units."
    )

with col2:
    st.metric(
        "RMSE",
        "19.59",
        help="Root Mean Squared Error: penalizes larger prediction errors."
    )

with col3:
    st.metric(
        "R² Score",
        "0.7573",
        help="The model explains approximately 75.73% of the variation in the test data."
    )
st.divider()

st.subheader("🤖 Model Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Algorithm", "Extra Trees")

with col2:
    st.metric("Prediction Target", "Daily Sales")

with col3:
    st.metric("Forecast Horizon", "7 Days")

st.caption(
    "The Extra Trees Regressor uses historical sales, lag features, "
    "rolling averages, calendar information and pricing features."
)

st.divider()

# Key performance indicators
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Stores",
        len(inventory_data)
    )

with col2:
    st.metric(
        "Total Reorder Quantity",
        int(inventory_data["Reorder_Quantity"].sum())
    )

with col3:
    st.metric(
        "High Risk Stores",
        (inventory_data["Stockout_Risk"] == "High Risk").sum()
    )

with col4:
    st.metric(
        "Reorder Required",
        (inventory_data["Inventory_Status"] == "Reorder Required").sum()
    )

st.divider()

# Inventory report
st.subheader("Inventory Intelligence Report")

st.dataframe(
    inventory_data,
    use_container_width=True
)

st.divider()

st.subheader("🔍 Store-Level Inventory Analysis")


selected_store = st.selectbox(
    "Select a Store",
    inventory_data.index.tolist()
)

store_data = inventory_data.loc[selected_store]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Predicted Daily Demand",
        round(store_data["Average_Daily_Demand"], 2)
    )

with col2:
    st.metric(
        "Current Stock",
        int(store_data["Current_Stock"])
    )

with col3:
    st.metric(
        "Days of Inventory",
        round(store_data["Days_of_Inventory"], 2)
    )

st.write("**Inventory Status:**", store_data["Inventory_Status"])
st.write("**Stockout Risk:**", store_data["Stockout_Risk"])
st.write("**Recommended Reorder Quantity:**", int(store_data["Reorder_Quantity"]))

st.divider()

# Prepare selected store forecast
selected_forecast = future_forecasts[
    future_forecasts["store_id"] == selected_store
].sort_values("date").copy()

selected_forecast["predicted_sales"] = (
    selected_forecast["predicted_sales"].clip(lower=0)
)

selected_forecast = selected_forecast.head(7)

# Total predicted demand
total_forecast_demand = selected_forecast["predicted_sales"].sum()

st.metric(
    "Total Predicted Demand (7 Days)",
    f"{total_forecast_demand:.0f} units"
)

average_daily_forecast = selected_forecast["predicted_sales"].mean()

st.metric(
    "Average Daily Forecast",
    f"{average_daily_forecast:.1f} units"
)

peak_demand = selected_forecast.loc[
    selected_forecast["predicted_sales"].idxmax()
]

lowest_demand = selected_forecast.loc[
    selected_forecast["predicted_sales"].idxmin()
]

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Peak Demand Day",
        f"{peak_demand['predicted_sales']:.1f} units",
        peak_demand["date"].strftime("%d %b %Y")
    )

with col2:
    st.metric(
        "Lowest Demand Day",
        f"{lowest_demand['predicted_sales']:.1f} units",
        lowest_demand["date"].strftime("%d %b %Y")
    )

first_day_demand = selected_forecast["predicted_sales"].iloc[0]
last_day_demand = selected_forecast["predicted_sales"].iloc[-1]

demand_change = last_day_demand - first_day_demand

st.metric(
    "Demand Change (First to Last Day)",
    f"{demand_change:+.1f} units",
    delta=f"{demand_change:+.1f} units"
)

if demand_change > 0:
    st.success("📈 Demand Trend: Increasing")
elif demand_change < 0:
    st.warning("📉 Demand Trend: Decreasing")
else:
    st.info("➡️ Demand Trend: Stable")

forecast_std = selected_forecast["predicted_sales"].std()

st.metric(
    "Forecast Demand Variability",
    f"{forecast_std:.1f} units"
)

forecast_range = (
    selected_forecast["predicted_sales"].max()
    - selected_forecast["predicted_sales"].min()
)

st.metric(
    "Forecast Demand Range",
    f"{forecast_range:.1f} units"
)

if forecast_std > 30:
    st.warning("⚠️ Demand varies significantly across the forecast period.")
elif forecast_std > 15:
    st.info("ℹ️ Demand shows moderate variation.")
else:
    st.success("✅ Demand is relatively stable.")

st.caption(
    "Note: Forecast variability measures changes in predicted daily demand. "
    "It does not represent prediction error or model uncertainty."
)

forecast_start = selected_forecast["date"].min().strftime("%d %b %Y")
forecast_end = selected_forecast["date"].max().strftime("%d %b %Y")

st.caption(
    f"Forecast Period: {forecast_start} to {forecast_end}"
)

# Forecast chart
st.subheader("📈 7-Day Demand Forecast")

st.line_chart(
    selected_forecast.set_index("date")["predicted_sales"],
    y_label="Predicted Sales (Units)",
    x_label="Forecast Date"
)
st.subheader("📋 Daily Forecast Details")

forecast_display = selected_forecast[
    ["date", "predicted_sales"]
].copy()

forecast_display["date"] = forecast_display["date"].dt.strftime("%d %b %Y")

forecast_display["predicted_sales"] = (
    forecast_display["predicted_sales"].round(1)
)

forecast_display.columns = [
    "Forecast Date",
    "Predicted Demand (Units)"
]

st.dataframe(
    forecast_display,
    use_container_width=True,
    hide_index=True
)

if len(forecast_display) == 7:
    st.success("✅ Forecast report contains all 7 days.")
else:
    st.error("⚠️ Forecast report does not contain 7 days.")

st.download_button(
    label="📥 Download Store Forecast",
    data=forecast_display.to_csv(index=False).encode("utf-8"),
    file_name=f"{selected_store}_7_day_forecast.csv",
    mime="text/csv"
)

st.divider()

st.subheader("⚠️ Stockout Risk by Store")

risk_counts = inventory_data["Stockout_Risk"].value_counts()

st.bar_chart(
    risk_counts,
    y_label="Number of Stores"
)

st.divider()

st.subheader("🧪 Inventory Simulator")

sim_stock = st.slider(
    "Adjust Current Stock",
    min_value=0,
    max_value=2000,
    value=int(store_data["Current_Stock"])
)

lead_time = st.slider(
    "Supplier Lead Time (Days)",
    min_value=1,
    max_value=30,
    value=7
)

daily_demand = store_data["Average_Daily_Demand"]

# Adjust safety stock dynamically from the original 7-day baseline
base_safety_stock = store_data["Safety_Stock"]

safety_stock = int(np.ceil(
    base_safety_stock * np.sqrt(lead_time / 7)
))

sim_reorder_point = int(
    np.ceil(daily_demand * lead_time + safety_stock)
)

sim_reorder_quantity = max(
    sim_reorder_point - sim_stock,
    0
)

lead_time_demand = daily_demand * lead_time

sim_days_remaining = (
    sim_stock / daily_demand if daily_demand > 0 else 0
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Simulated Reorder Point", sim_reorder_point)

with col2:
    st.metric("Recommended Reorder", sim_reorder_quantity)

with col3:
    st.metric(
        "Inventory Status",
        "Reorder Required" if sim_stock <= sim_reorder_point
        else "Stock Sufficient"
    )

with col4:
    st.metric(
        "Estimated Days of Stock",
        f"{sim_days_remaining:.1f} days"
    )

st.write("### 📦 Inventory Health")

inventory_health = min(
    sim_stock / sim_reorder_point,
    1.0
) if sim_reorder_point > 0 else 0

st.progress(inventory_health)

if inventory_health < 0.5:
    st.error("🔴 Critical Inventory Level")
elif inventory_health < 1.0:
    st.warning("🟡 Inventory Needs Attention")
else:
    st.success("🟢 Healthy Inventory Level")

st.metric(
    "Inventory Health",
    f"{inventory_health * 100:.1f}%",
    help="Percentage of the reorder point covered by current stock."
)

if sim_stock <= sim_reorder_point:
    st.info(
        f"Recommendation: Reorder {sim_reorder_quantity} units "
        f"to reach the reorder point."
    )
else:
    st.success(
        "Recommendation: Current stock is sufficient. "
        "No reorder is required right now."
    )

if sim_days_remaining <= lead_time:
    st.error(
        "🚨 Urgent: Estimated stock coverage is lower "
        "than supplier lead time."
    )
else:
    st.success(
        "Stock coverage is sufficient for the supplier lead time."
    )

st.caption(
    f"Current Stock: {sim_stock} / "
    f"Reorder Point: {sim_reorder_point} units"
)

with st.expander("📊 View Reorder Calculation"):
    st.write(f"Average Daily Demand: {daily_demand:.2f} units")
    st.write(f"Lead-Time Demand: {lead_time_demand:.2f} units")
    st.write(f"Dynamic Safety Stock: {safety_stock} units")
    st.write(f"Simulated Reorder Point: {sim_reorder_point} units")

if sim_stock <= sim_reorder_point:
    st.error(
        "⚠️ Stock Alert: Reordering is recommended for this store."
    )
else:
    st.success(
        "✅ Stock Level: Current inventory is above the reorder point."
    )



st.divider()

st.subheader("🧠 What Influences Demand Predictions?")

importance_data = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

top_features = importance_data.head(10).sort_values(
    by="Importance"
)

st.bar_chart(
    top_features.set_index("Feature"),
    y_label="Importance"
)

st.divider()

st.subheader("📥 Download Reports")

col1, col2 = st.columns(2)

with col1:
    inventory_csv = inventory_data.to_csv().encode("utf-8")

    st.download_button(
        label="Download Inventory Report",
        data=inventory_csv,
        file_name="inventory_intelligence_report.csv",
        mime="text/csv"
    )

with col2:
    forecast_csv = future_forecasts.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Demand Forecast",
        data=forecast_csv,
        file_name="future_demand_forecast.csv",
        mime="text/csv"
    )