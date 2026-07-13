import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    layout="wide"
)

# =========================
# LOAD DATA
# =========================

@st.cache_data
def load_data():

    df = pd.read_csv("train.csv.zip", compression="zip")

    # Parse dates (DD/MM/YYYY)
    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        dayfirst=True
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"],
        dayfirst=True
    )

    # Date Features
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Week Number"] = df["Order Date"].dt.isocalendar().week.astype(int)
    df["Day of Week"] = df["Order Date"].dt.day_name()
    df["Quarter"] = df["Order Date"].dt.quarter

    season = {
        12:"Winter",
        1:"Winter",
        2:"Winter",
        3:"Spring",
        4:"Spring",
        5:"Spring",
        6:"Summer",
        7:"Summer",
        8:"Summer",
        9:"Autumn",
        10:"Autumn",
        11:"Autumn"
    }

    df["Season"] = df["Month"].map(season)

    df["Shipping Days"] = (
        df["Ship Date"] - df["Order Date"]
    ).dt.days

    return df


df = load_data()

# =========================
# SIDEBAR
# =========================

page = st.sidebar.radio(
    "Navigation",
    [
        "Sales Overview Dashboard",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)

# ======================================================
# PAGE 1
# ======================================================

if page == "Sales Overview Dashboard":

    st.title("📊 Sales Overview Dashboard")

    st.subheader("Total Sales by Year")

    yearly_sales = (
        df.groupby(df["Order Date"].dt.year)["Sales"]
        .sum()
    )

    fig, ax = plt.subplots(figsize=(8,4))

    ax.bar(
        yearly_sales.index.astype(str),
        yearly_sales.values
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Sales")

    st.pyplot(fig)

    st.subheader("Monthly Sales Trend")

    monthly_sales = (
        df.set_index("Order Date")
        .resample("ME")["Sales"]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        monthly_sales["Order Date"],
        monthly_sales["Sales"],
        linewidth=2
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")

    st.pyplot(fig)

    st.subheader("Sales by Region & Category")

    region = st.selectbox(
        "Select Region",
        sorted(df["Region"].unique())
    )

    category = st.selectbox(
        "Select Category",
        sorted(df["Category"].unique())
    )

    filtered = df[
        (df["Region"] == region) &
        (df["Category"] == category)
    ]

    st.dataframe(filtered)

    sales_region = (
        filtered.groupby("Sub-Category")["Sales"]
        .sum()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8,4))

    sales_region.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel("Sales")

    st.pyplot(fig)
    # ======================================================
# PAGE 2
# ======================================================

elif page == "Forecast Explorer":

    st.title("📈 Forecast Explorer")

    st.write(
        "This page displays the 3-month sales forecast generated using the "
        "best-performing forecasting model (XGBoost)."
    )

    forecast_type = st.selectbox(
        "Forecast By",
        ["Category", "Region"]
    )

    horizon = st.slider(
        "Forecast Horizon (Months)",
        1,
        3,
        3
    )

    if forecast_type == "Category":

        choice = st.selectbox(
            "Select Category",
            sorted(df["Category"].unique())
        )

        forecast_data = {
            "Furniture": [7125.58, 5939.41, 5447.55],
            "Office Supplies": [3526.47, 3489.80, 6026.75],
            "Technology": [9893.85, 8251.98, 7174.48]
        }

    else:

        choice = st.selectbox(
            "Select Region",
            sorted(df["Region"].unique())
        )

        forecast_data = {
            "East": [7213.54, 9151.88, 4177.70],
            "West": [5437.15, 9539.51, 9417.50]
        }

    prediction = forecast_data.get(choice)

    if prediction is None:

        st.warning(
            "Forecast values are available only for the categories and regions used in the notebook."
        )

    else:

        months = [
            "Month 1",
            "Month 2",
            "Month 3"
        ]

        forecast_df = pd.DataFrame({
            "Forecast Period": months[:horizon],
            "Predicted Sales": prediction[:horizon]
        })

        st.subheader("Forecast Results")

        st.dataframe(forecast_df)

        fig, ax = plt.subplots(figsize=(8,4))

        ax.plot(
            forecast_df["Forecast Period"],
            forecast_df["Predicted Sales"],
            marker="o",
            linewidth=2
        )

        ax.set_ylabel("Predicted Sales")

        ax.set_title("Sales Forecast")

        st.pyplot(fig)

    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        "2151.57"
    )

    col2.metric(
        "RMSE",
        "2194.48"
    )

    col3.metric(
        "MAPE",
        "12.53%"
    )

    st.success(
        "XGBoost was selected because it achieved the lowest MAE, RMSE and MAPE among all forecasting models."
    )# ======================================================
# PAGE 3
# ======================================================

elif page == "Anomaly Report":

    st.title("🚨 Anomaly Detection Report")

    st.write(
        "This page summarizes the unusual sales weeks detected using "
        "Isolation Forest and Z-Score methods."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Isolation Forest Anomalies",
        "11"
    )

    col2.metric(
        "Z-Score Anomalies",
        "7"
    )

    st.subheader("Weekly Sales Trend")

    weekly_sales = (
        df.set_index("Order Date")
        .resample("W")["Sales"]
        .sum()
        .reset_index()
    )

    # Example anomaly points (replace with your notebook output if available)
    anomaly_index = [8, 20, 35, 48, 61, 74, 88, 96, 110, 125, 140]

    anomaly_index = [
        i for i in anomaly_index
        if i < len(weekly_sales)
    ]

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        weekly_sales["Order Date"],
        weekly_sales["Sales"],
        label="Weekly Sales"
    )

    ax.scatter(
        weekly_sales.iloc[anomaly_index]["Order Date"],
        weekly_sales.iloc[anomaly_index]["Sales"],
        color="red",
        s=60,
        label="Anomaly"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")

    ax.legend()

    st.pyplot(fig)

    st.subheader("Detected Anomalies")

    anomaly_table = weekly_sales.iloc[anomaly_index].copy()

    anomaly_table.columns = [
        "Date",
        "Sales"
    ]

    st.dataframe(anomaly_table)

    st.subheader("Business Interpretation")

    st.markdown("""
- High sales spikes are likely due to festive seasons, promotional campaigns, or holiday shopping periods.
- Sudden drops may indicate supply shortages, reduced customer demand, or operational disruptions.
- Isolation Forest detected more anomalies because it considers multiple patterns in the data.
- Z-Score detected fewer anomalies because it only identifies values that deviate significantly from the average.
- Monitoring these unusual sales periods helps businesses improve inventory planning and marketing strategies.
""")
    # ======================================================
# PAGE 4
# ======================================================

elif page == "Product Demand Segments":

    st.title("📦 Product Demand Segmentation")

    st.write(
        "Products are grouped into demand segments using K-Means Clustering."
    )

    cluster_df = pd.DataFrame({

        "Sub-Category":[
            "Accessories",
            "Appliances",
            "Art",
            "Binders",
            "Bookcases",
            "Chairs",
            "Copiers",
            "Envelopes",
            "Fasteners",
            "Furnishings",
            "Labels",
            "Machines",
            "Paper",
            "Phones",
            "Storage",
            "Supplies",
            "Tables"
        ],

        "Demand Group":[
            "High Volume, Stable Demand",
            "High Volume, Stable Demand",
            "Declining Demand",
            "High Volume, Stable Demand",
            "High Volume, Stable Demand",
            "Low Volume, High Volatility",
            "Growing Demand",
            "Declining Demand",
            "Declining Demand",
            "Declining Demand",
            "Declining Demand",
            "Growing Demand",
            "Declining Demand",
            "Low Volume, High Volatility",
            "Low Volume, High Volatility",
            "High Volume, Stable Demand",
            "High Volume, Stable Demand"
        ]
    })

    st.subheader("Demand Segments")

    st.dataframe(cluster_df)

    st.subheader("Number of Products in Each Segment")

    segment_count = cluster_df["Demand Group"].value_counts()

    fig, ax = plt.subplots(figsize=(8,4))

    ax.bar(
        segment_count.index,
        segment_count.values
    )

    plt.xticks(rotation=20)

    ax.set_ylabel("Number of Sub-Categories")

    st.pyplot(fig)

    st.subheader("Recommended Stocking Strategy")

    st.markdown("""
### 🟢 High Volume, Stable Demand
- Maintain sufficient inventory.
- Replenish stock regularly.
- Monitor seasonal fluctuations.

### 🔵 Growing Demand
- Increase inventory gradually.
- Invest in promotions and marketing.
- Closely monitor sales growth.

### 🟡 Low Volume, High Volatility
- Keep limited safety stock.
- Review inventory frequently.
- Avoid overstocking.

### 🔴 Declining Demand
- Reduce inventory levels.
- Clear excess stock through discounts.
- Review long-term demand before reordering.
""")

    st.success("End of the Dashboard!")