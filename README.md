# Live Hyderabad Air Quality (AQI) & Weather Forecaster

A real-time data science pipeline that fetches live hourly air pollution and weather data for Hyderabad, India via REST APIs, visualizes environmental trends, and forecasts PM2.5 levels using time-series machine learning.

## Project Architecture
1. **Live API Ingestion:** Fetches real-time hourly pollutants (`PM2.5`, `PM10`, `CO`, `NO2`) and meteorological data (`temperature`, `humidity`, `wind speed`) from the Open-Meteo Air Quality & Weather APIs.
2. **Exploratory Data Analysis:** Plots multi-day pollution trajectories and generates a correlation heatmap between weather conditions and particulate levels.
3. **Time-Series Feature Engineering:** Constructs lag features (`pm2_5_lag1`, `pm2_5_lag2`) and cyclical hour features while preserving chronological train/test splits to prevent data leakage.
4. **Forecasting Model:** Trains a `RandomForestRegressor` to predict next-hour PM2.5 concentrations, evaluated using **MAE** and **R² Score**.

## Tech Stack
- Python, Requests (REST APIs), Pandas, Matplotlib, Seaborn, Scikit-Learn, Google Colab
