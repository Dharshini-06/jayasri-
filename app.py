import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Pollution Dashboard", layout="wide")

# ---------- TITLE ----------
st.title("🌍 Environmental Pollution Monitoring Dashboard")

# ---------- FILE UPLOAD ----------
uploaded_file = st.file_uploader("📂 Upload your dataset (Excel)", type=["xlsx"])

# ---------- MAIN ----------
if uploaded_file:

    df = pd.read_excel(uploaded_file)

    st.success("✅ Dataset uploaded successfully")

    # ---------- AUTO DETECT ----------
    columns = df.columns

    date_col = None
    for col in columns:
        if "date" in col.lower():
            date_col = col
            break

    numeric_cols = df.select_dtypes(include=['number']).columns
    aqi_col = numeric_cols[0] if len(numeric_cols) > 0 else None

    object_cols = df.select_dtypes(include=['object']).columns
    location_col = object_cols[0] if len(object_cols) > 0 else None

    if not aqi_col or not location_col:
        st.error("⚠️ Required columns not found")
    else:

        # ---------- SIDEBAR ----------
        st.sidebar.header("Filters")

        # AQI RANGE
        min_aqi = int(df[aqi_col].min())
        max_aqi = int(df[aqi_col].max())

        aqi_range = st.sidebar.slider(
            "Select AQI Range",
            min_aqi,
            max_aqi,
            (min_aqi, max_aqi)
        )

        df = df[(df[aqi_col] >= aqi_range[0]) & (df[aqi_col] <= aqi_range[1])]

        # AQI CATEGORY
        def categorize_aqi(aqi):
            if aqi <= 50:
                return "Good"
            elif aqi <= 100:
                return "Moderate"
            elif aqi <= 150:
                return "Unhealthy"
            else:
                return "Very Unhealthy"

        df["AQI_Category"] = df[aqi_col].apply(categorize_aqi)

        category = st.sidebar.multiselect(
            "Select AQI Category",
            ["Good", "Moderate", "Unhealthy", "Very Unhealthy"],
            default=["Good", "Moderate", "Unhealthy", "Very Unhealthy"]
        )

        df = df[df["AQI_Category"].isin(category)]

        # ---------- EMPTY CHECK ----------
        if df.empty:
            st.warning("⚠️ No data available for selected filters")
        else:

            # ---------- KPI ----------
            col1, col2, col3 = st.columns(3)

            col1.metric("Average AQI", int(df[aqi_col].mean()))
            col2.metric("Max AQI", int(df[aqi_col].max()))
            col3.metric("Min AQI", int(df[aqi_col].min()))

            # ---------- GRAPH ----------
            st.subheader("📈 AQI Trend")

            if date_col:
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
                df = df.sort_values(date_col)
                fig1 = px.line(df, x=date_col, y=aqi_col)
            else:
                fig1 = px.line(df, y=aqi_col)

            st.plotly_chart(fig1, use_container_width=True)

            # ---------- TOP 5 ----------
            st.subheader("🏙 Top 5 Polluted Locations")

            top_df = df.groupby(location_col)[aqi_col].mean().reset_index()
            top_df = top_df.sort_values(by=aqi_col, ascending=False).head(5)

            fig2 = px.bar(top_df, x=location_col, y=aqi_col)
            st.plotly_chart(fig2, use_container_width=True)

            # ---------- MAP ----------
            st.subheader("🌍 Pollution Map")

            # Create lat/lon if not present
            if "Latitude" not in df.columns or "Longitude" not in df.columns:
                df["Latitude"] = np.random.uniform(10, 20, len(df))
                df["Longitude"] = np.random.uniform(70, 80, len(df))

            # Rename to required format
            df = df.rename(columns={
                "Latitude": "lat",
                "Longitude": "lon"
            })

            st.map(df[["lat", "lon"]])

            # ---------- ML PREDICTION ----------
            st.subheader("🤖 AQI Prediction")

            df = df.reset_index()
            X = np.array(df.index).reshape(-1, 1)
            y = df[aqi_col].values

            model = LinearRegression()
            model.fit(X, y)

            future_X = np.arange(len(df), len(df) + 30).reshape(-1, 1)
            future_pred = model.predict(future_X)

            future_df = pd.DataFrame({
                "Index": future_X.flatten(),
                "Prediction": future_pred
            })

            fig_pred = px.line()
            fig_pred.add_scatter(x=df.index, y=df[aqi_col], mode='lines', name="Actual")
            fig_pred.add_scatter(x=future_df["Index"], y=future_df["Prediction"], mode='lines', name="Prediction")

            st.plotly_chart(fig_pred, use_container_width=True)

            # ---------- AQI STATUS ----------
            st.subheader("🌡 AQI Status Indicator")

            avg_aqi = df[aqi_col].mean()

            if avg_aqi <= 50:
                st.success(f"Good Air Quality 🌿 (AQI: {int(avg_aqi)})")
            elif avg_aqi <= 100:
                st.info(f"Moderate Air Quality 😐 (AQI: {int(avg_aqi)})")
            elif avg_aqi <= 150:
                st.warning(f"Unhealthy for Sensitive Groups ⚠️ (AQI: {int(avg_aqi)})")
            else:
                st.error(f"Unhealthy Air Quality 🚨 (AQI: {int(avg_aqi)})")

else:
    st.info("⬆️ Please upload your dataset to view dashboard")