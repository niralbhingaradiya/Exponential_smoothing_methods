import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import yfinance as yf
 
# Load dataset: monthly airline passengers (or use stock for non-seasonal)
df = yf.download("MSFT", start="2020-01-01", end="2023-01-01")
data = df["Close"].resample("M").mean()  # monthly average
 
# Plot original data
plt.figure(figsize=(10, 4))
plt.plot(data, label="Monthly Avg Close")
plt.title("Microsoft Monthly Stock Price")
plt.ylabel("Price ($)")
plt.grid(True)
plt.show()
 
# Apply Holt-Winters: additive trend, no seasonality
model = ExponentialSmoothing(data, trend='add', seasonal=None)
model_fit = model.fit()
 
# Forecast 6 future points
forecast = model_fit.forecast(steps=6)
 
# Plot results
plt.figure(figsize=(10, 4))
plt.plot(data, label="Observed")
plt.plot(forecast, label="Forecast", linestyle='--')
plt.title("Holt's Linear Trend Forecast – MSFT")
plt.ylabel("Price ($)")
plt.legend()
plt.grid(True)
plt.show()