import pandas as pd

df = pd.read_csv("data/Superstore.csv", encoding="latin1")

print(df.head())
print(df.info())

df["Order Date"] = pd.to_datetime(df["Order Date"])

print(df.info())

df.set_index("Order Date", inplace=True)

monthly_sales = df["Sales"].resample("ME").sum()

print(monthly_sales.head())

import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.savefig("monthly_sales_trend.png")
plt.close()  

monthly_sales = monthly_sales.reset_index()


monthly_sales["Year"] = monthly_sales["Order Date"].dt.year
monthly_sales["Month"] = monthly_sales["Order Date"].dt.month

 
print(monthly_sales.head())

from sklearn.model_selection import train_test_split

X = monthly_sales[["Year", "Month"]]
y = monthly_sales["Sales"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("MAE:", mae)
print("RMSE:", rmse)

plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()
plt.title("Actual vs Predicted Sales")
plt.savefig("model_prediction.png")
plt.close()


from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

mae_rf = mean_absolute_error(y_test, rf_predictions)
rmse_rf = np.sqrt(mean_squared_error(y_test, rf_predictions))

print("Random Forest MAE:", mae_rf)
print("Random Forest RMSE:", rmse_rf)

plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual")
plt.plot(rf_predictions, label="Random Forest Predicted")
plt.legend()
plt.title("Random Forest - Actual vs Predicted")
plt.savefig("RandomForest_prediction.png")
plt.close()


last_date = monthly_sales["Order Date"].max()

# Generate next 3 months
future_dates = pd.date_range(
    start=last_date + pd.offsets.MonthEnd(1),
    periods=3,
    freq="ME"
)

future_df = pd.DataFrame({
    "Year": future_dates.year,
    "Month": future_dates.month
})

future_predictions = model.predict(future_df)

print("Next 3 Months Forecast:")
print(future_predictions)

