import streamlit as st
import requests
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Live Hyderabad AQI Forecaster", page_icon="🌤️", layout="wide")
st.title("🌤️ Live Hyderabad Air Quality (AQI) & Weather Forecaster")
st.write("Real-time air pollution telemetry and next-hour PM2.5 machine learning forecast powered by Open-Meteo APIs.")

# City selector so recruiters can also test other Indian cities!
cities = {
    "Hyderabad": (17.3850, 78.4867),
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090)
}
city = st.selectbox("Select Indian City:", list(cities.keys()))
lat, lon = cities[city]

@st.cache_data(ttl=1800)
def fetch_live_data(lat, lon):
    aqi_params = {
        "latitude": lat, "longitude": lon,
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide",
        "past_days": 7, "forecast_days": 1, "timezone": "Asia/Kolkata"
    }
    weather_params = {
        "latitude": lat, "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "past_days": 7, "forecast_days": 1, "timezone": "Asia/Kolkata"
    }
    aqi_res = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=aqi_params).json()
    weather_res = requests.get("https://api.open-meteo.com/v1/forecast", params=weather_params).json()
    df = pd.merge(pd.DataFrame(aqi_res['hourly']), pd.DataFrame(weather_res['hourly']), on='time')
    df['time'] = pd.to_datetime(df['time'])
    return df.dropna().reset_index(drop=True)
df = fetch_live_data(lat, lon)

# Feature Engineering & ML Model
df_ml = df.copy()
df_ml['hour'] = df_ml['time'].dt.hour
df_ml['pm2_5_lag1'] = df_ml['pm2_5'].shift(1)
df_ml['pm2_5_lag2'] = df_ml['pm2_5'].shift(2)
df_ml = df_ml.dropna().reset_index(drop=True)

features = ['hour', 'pm2_5_lag1', 'pm2_5_lag2', 'pm10', 'carbon_monoxide',
            'nitrogen_dioxide', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']
X, y = df_ml[features], df_ml['pm2_5']

split_idx = len(df_ml) - 24
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X.iloc[:split_idx], y.iloc[:split_idx])

preds = model.predict(X.iloc[split_idx:])
mae = mean_absolute_error(y.iloc[split_idx:], preds)
next_hour_pred = model.predict(X.iloc[[-1]])[0]

# Top Metrics Row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current PM2.5", f"{df['pm2_5'].iloc[-1]:.1f} µg/m³")
col2.metric("Predicted Next-Hour PM2.5", f"{next_hour_pred:.1f} µg/m³")
col3.metric("Current Temperature", f"{df['temperature_2m'].iloc[-1]:.1f} °C")
col4.metric("Model Error (24h MAE)", f"{mae:.2f} µg/m³")

# Live Trend Chart
st.subheader(f"📈 Live PM2.5 & PM10 Trend in {city} (Past 7 Days)")
st.line_chart(df.set_index('time')[['pm2_5', 'pm10']])

# Actual vs Predicted Chart
st.subheader("🤖 Model Validation: Actual vs. Predicted PM2.5 (Last 24 Hours)")
val_df = pd.DataFrame({
    "Actual PM2.5": y.iloc[split_idx:].values,
    "Predicted PM2.5": preds
}, index=df_ml['time'].iloc[split_idx:])
st.line_chart(val_df)
