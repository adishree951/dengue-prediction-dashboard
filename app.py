import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import xgboost as xgb
import plotly.graph_objects as go

# 🧭 Streamlit page setup
st.set_page_config(page_title="Global Dengue Prediction Dashboard", layout="wide")
st.title("🌎 Dengue Cases & Weather Prediction Dashboard (Global Model)")

# ---------------------- 1️⃣ LOAD DATA ----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("dengue_weather_merged_state.csv")
    df.replace(["NRNR", "00"], np.nan, inplace=True)
    df['date'] = pd.to_datetime(df['date'])

    numeric_cols = ['cases', 'temperature_2m_max', 'temperature_2m_min',
                    'precipitation_sum', 'rain_sum', 'wind_speed_10m_max']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['cases'].fillna(0, inplace=True)
    for col in numeric_cols[1:]:
        df[col].fillna(df[col].mean(), inplace=True)

    df = df[df['state'].str.lower() != 'total']
    return df

df = load_data()

# 🗓️ Convert to Weekly Granularity (better temporal variation)
df = df.groupby(["state", pd.Grouper(key="date", freq="W")]).mean(numeric_only=True).reset_index()

# ---------------------- 2️⃣ FEATURE ENGINEERING ----------------------
df['cases_lag_1'] = df.groupby('state')['cases'].shift(1).fillna(0)
df['cases_lag_2'] = df.groupby('state')['cases'].shift(2).fillna(0)
df['cases_roll_3'] = df.groupby('state')['cases'].rolling(3).mean().reset_index(level=0, drop=True).fillna(0)
df['month'] = df['date'].dt.month
df['week'] = df['date'].dt.isocalendar().week
df['dayofyear'] = df['date'].dt.dayofyear
df["rain_temp_interaction"] = df["rain_sum"] * df["temperature_2m_max"]

# Encode state
df["state_encoded"] = df["state"].astype("category").cat.codes

features = [
    "state_encoded", "temperature_2m_max", "temperature_2m_min",
    "rain_sum", "wind_speed_10m_max", "cases_lag_1", "cases_lag_2",
    "cases_roll_3", "month", "week", "dayofyear", "rain_temp_interaction"
]
target = "cases"

# ---------------------- 3️⃣ FILTER OPTIONS ----------------------
st.sidebar.header("Filters")
states = df['state'].unique()
selected_state = st.sidebar.selectbox("Select State to Visualize", states)
selected_years = st.sidebar.slider("Select Year Range",
                                   int(df['date'].dt.year.min()),
                                   int(df['date'].dt.year.max()),
                                   (2019, 2024))

filtered_df = df[(df['state'] == selected_state) &
                 (df['date'].dt.year >= selected_years[0]) &
                 (df['date'].dt.year <= selected_years[1])]

st.subheader(f"📄 Data Preview for {selected_state} ({selected_years[0]}–{selected_years[1]})")
st.dataframe(filtered_df.head(10))

# ---------------------- 4️⃣ GLOBAL MODEL TRAINING ----------------------
X = df[features]
y = np.log1p(df[target])  # log transform for stability

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, shuffle=True)

models = {
    "XGBoost": xgb.XGBRegressor(objective='reg:squarederror', n_estimators=200, learning_rate=0.1, max_depth=5),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5),
    "Linear Regression": LinearRegression()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"RMSE": rmse, "R2": r2}

results_df = pd.DataFrame(results).T
st.subheader("📊 Model Performance (Global Training)")
st.dataframe(results_df.style.format({"RMSE": "{:.2f}", "R2": "{:.2f}"}))

best_model_name = results_df['RMSE'].idxmin()
best_model = models[best_model_name]
st.success(f"🏆 Best Global Model: {best_model_name}")

# ---------------------- 5️⃣ PREDICTION INTERFACE ----------------------
st.subheader("🔮 Predict Dengue Cases (Global Model)")
input_data = []
for feature in features:
    mean_val = float(df[feature].mean())
    input_data.append(st.number_input(f"{feature}", value=mean_val))

input_df = pd.DataFrame([input_data], columns=features)
input_scaled = scaler.transform(input_df)
predicted_cases = np.expm1(best_model.predict(input_scaled))[0]
st.info(f"Predicted Dengue Cases: {predicted_cases:.0f}")

# ---------------------- 6️⃣ FEATURE IMPORTANCE ----------------------
if hasattr(best_model, "feature_importances_"):
    st.subheader(f"Feature Importance ({best_model_name})")
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": best_model.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(importance_df["Feature"], importance_df["Importance"], color="teal")
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance ({best_model_name})")
    st.pyplot(fig)
    st.dataframe(importance_df)

# ---------------------- 7️⃣ STATE-LEVEL VISUALIZATION ----------------------
st.subheader(f"📈 Actual vs Predicted Dengue Cases for {selected_state}")

# Predict only for selected state's records
X_state = filtered_df[features]
X_state_scaled = scaler.transform(X_state)
y_state_pred = np.expm1(best_model.predict(X_state_scaled))

fig = go.Figure()
fig.add_trace(go.Scatter(x=filtered_df["date"], y=filtered_df["cases"],
                         mode="lines+markers", name="Actual Cases", line=dict(color="blue")))
fig.add_trace(go.Scatter(x=filtered_df["date"], y=y_state_pred,
                         mode="lines+markers", name="Predicted Cases", line=dict(color="red", dash="dash")))
fig.update_layout(title=f"Actual vs Predicted Dengue Cases ({best_model_name}) - {selected_state}",
                  xaxis_title="Date", yaxis_title="Dengue Cases",
                  hovermode="x unified", template="plotly_white")
st.plotly_chart(fig, use_container_width=True)

# ---------------------- 8️⃣ MODEL PERFORMANCE SUMMARY PLOTS ----------------------
st.subheader("📊 Model Performance Summary")
fig, ax = plt.subplots(figsize=(8, 4))
results_df["RMSE"].plot(kind="bar", color="tomato", ax=ax)
ax.set_title("RMSE Comparison")
ax.set_ylabel("RMSE")
st.pyplot(fig)

fig, ax = plt.subplots(figsize=(8, 4))
results_df["R2"].plot(kind="bar", color="seagreen", ax=ax)
ax.set_title("R² Score Comparison")
ax.set_ylabel("R²")
st.pyplot(fig)