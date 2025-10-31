import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import timedelta

# --------------------------------
# 1. Page Setup
# --------------------------------
st.set_page_config(page_title="🦟 Dengue Outbreak Prediction Dashboard", layout="wide")
st.title("🦟 Dengue Outbreak Prediction Dashboard")
st.markdown("Visualize dengue spread and forecast future outbreaks using **XGBoost** 📊")

# --------------------------------
# 2. Load Merged Dataset
# --------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("dengue_weather_merged_state.csv")
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    return df

df = load_data()

# Sidebar filter
st.sidebar.header("⚙️ Filter Options")
selected_state = st.sidebar.selectbox("Select State", df['state'].unique())
state_data = df[df['state'] == selected_state]

# --------------------------------
# 3. Exploratory Visualizations
# --------------------------------
st.subheader(f"📊 Data Visualization - {selected_state}")

# --- Trend of dengue cases ---
fig, ax = plt.subplots(figsize=(10, 4))
sns.lineplot(data=state_data, x='date', y='cases', ax=ax, color='red')
ax.set_title(f"Dengue Cases Over Time in {selected_state}")
ax.set_xlabel("Date")
ax.set_ylabel("Cases")
st.pyplot(fig)

# --- Temperature vs Cases ---
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=state_data, x='temperature_2m_max', y='cases',
        hue='rain_sum', palette='coolwarm', ax=ax
    )
    ax.set_title("Temperature vs Dengue Cases (color = Rainfall)")
    st.pyplot(fig)

with col2:
    corr = state_data[['cases', 'temperature_2m_max', 'temperature_2m_min',
                       'precipitation_sum', 'rain_sum', 'wind_speed_10m_max']].corr()
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=True, cmap='YlGnBu', ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

# --- Monthly pattern ---
monthly_avg = state_data.groupby('month')['cases'].mean()
fig, ax = plt.subplots()
monthly_avg.plot(kind='bar', color='orange', ax=ax)
ax.set_title("Average Monthly Dengue Cases")
ax.set_xlabel("Month")
ax.set_ylabel("Average Cases")
st.pyplot(fig)

# --- Temperature / Humidity / Rainfall impact ---
st.subheader("🌦 Weather Influence on Dengue Cases")
fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(data=state_data, x='date', y='temperature_2m_max', label='Temp Max', color='tomato', ax=ax)
sns.lineplot(data=state_data, x='date', y='rain_sum', label='Rainfall', color='blue', ax=ax)
ax2 = ax.twinx()
sns.lineplot(data=state_data, x='date', y='cases', label='Cases', color='green', ax=ax2)
ax.set_title("Relationship Between Weather Factors and Dengue Cases")
ax.set_xlabel("Date")
ax.set_ylabel("Temperature / Rainfall")
ax2.set_ylabel("Cases")
st.pyplot(fig)

# --------------------------------
# 4. Model Training
# --------------------------------
st.subheader("🧠 Model Training & Evaluation")

features = ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum',
            'rain_sum', 'wind_speed_10m_max']
X = df[features]
y = df['cases']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

col1, col2 = st.columns(2)
col1.metric("Mean Absolute Error", f"{mae:.2f}")
col2.metric("R² Score", f"{r2:.2f}")

# --------------------------------
# 5. Prediction UI
# --------------------------------
st.subheader("🔮 Predict Dengue Cases (Custom Input)")

col1, col2, col3 = st.columns(3)

with col1:
    temp_max = st.slider("Max Temperature (°C)", float(df['temperature_2m_max'].min()), float(df['temperature_2m_max'].max()), float(df['temperature_2m_max'].mean()))
    temp_min = st.slider("Min Temperature (°C)", float(df['temperature_2m_min'].min()), float(df['temperature_2m_min'].max()), float(df['temperature_2m_min'].mean()))

with col2:
    rain_sum = st.slider("Rain Sum (mm)", float(df['rain_sum'].min()), float(df['rain_sum'].max()), float(df['rain_sum'].mean()))
    precip_sum = st.slider("Precipitation (mm)", float(df['precipitation_sum'].min()), float(df['precipitation_sum'].max()), float(df['precipitation_sum'].mean()))

with col3:
    wind_speed = st.slider("Wind Speed (m/s)", float(df['wind_speed_10m_max'].min()), float(df['wind_speed_10m_max'].max()), float(df['wind_speed_10m_max'].mean()))

if st.button("Predict"):
    input_data = np.array([[temp_max, temp_min, precip_sum, rain_sum, wind_speed]])
    predicted_cases = model.predict(input_data)[0]
    st.success(f"🧾 Predicted Dengue Cases: **{int(predicted_cases):,}**")

# --------------------------------
# 6. Future Forecast
# --------------------------------
st.subheader("📆 Future Forecast (Next Few Months)")

future_months = st.slider("Select Months to Forecast", 1, 12, 6)
last_date = state_data['date'].max()
future_dates = [last_date + timedelta(days=30 * i) for i in range(1, future_months + 1)]

recent = state_data.tail(90)
avg_temp_max = recent['temperature_2m_max'].mean()
avg_temp_min = recent['temperature_2m_min'].mean()
avg_precip = recent['precipitation_sum'].mean()
avg_rain = recent['rain_sum'].mean()
avg_wind = recent['wind_speed_10m_max'].mean()

future_inputs = np.array([[avg_temp_max, avg_temp_min, avg_precip, avg_rain, avg_wind]] * future_months)
future_preds = model.predict(future_inputs)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Cases": future_preds.astype(int)
})

st.dataframe(forecast_df)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(state_data['date'], state_data['cases'], label="Historical Cases", color="blue")
ax.plot(forecast_df['Date'], forecast_df['Predicted Cases'], label="Forecasted", color="red", linestyle="--")
ax.set_title(f"Future Forecast for {selected_state}")
ax.set_xlabel("Date")
ax.set_ylabel("Dengue Cases")
ax.legend()
st.pyplot(fig)

# --------------------------------
# 7. Footer
# --------------------------------
st.markdown("---")
st.markdown("**Developed by Adishree Srikumar 💡** — Predicting Dengue Trends with XGBoost 🌦")