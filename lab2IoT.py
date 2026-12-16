import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load and sort the data
df = pd.read_csv(
    "KAG_energydata_complete.csv",
    parse_dates=["date"],
    index_col="date"
)
df = df.sort_index()

print(df.shape)
print(df.isna().sum())  # Missing values by column
print(df.columns.tolist())

# Create time and lag features
df["hour"] = df.index.hour
df["day"] = df.index.day
df["dayofweek"] = df.index.dayofweek
df["weekend"] = (df["dayofweek"] >= 5).astype(int)

df["T1_lag1"] = df["T1"].shift(1)
df["T_out_lag1"] = df["T_out"].shift(1)
df = df.dropna()

print(df["hour"].value_counts())
print(df["weekend"].value_counts())

# Plot indoor and outdoor temperature
df[["T1", "T_out"]].plot(
    figsize=(12, 6),
    title="Indoor and outdoor temperature"
)
plt.ylabel("Temperature (°C)")
plt.tight_layout()
plt.savefig("fig1_temperature.png", dpi=150)
plt.show()

# Plot appliance energy use
df["Appliances"].plot(
    kind="hist",
    bins=50,
    figsize=(8, 5),
    title="Distribution of appliance energy use"
)
plt.xlabel("Energy use (Wh)")
plt.tight_layout()
plt.savefig("fig2_appliances.png", dpi=150)
plt.show()

# Plot the correlation matrix
corr = df[["T1", "T_out", "Appliances"]].corr()
print(corr)

sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig("fig3_correlation.png", dpi=150)
plt.show()

# Save the cleaned data and select model features
df.to_csv("cleaned_data.csv")

y = df["T1"]
x = df[["T_out", "hour", "dayofweek", "weekend", "T1_lag1", "T_out_lag1"]]

print(x.head())
print(y.head())

# Split chronologically: first 80% for training, last 20% for testing
split_index = int(len(df) * 0.8)

x_train = x.iloc[:split_index]
x_test = x.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)

# Train and evaluate linear regression
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.3f} °C")
print(f"MSE: {mse:.3f}")
print(f"RMSE: {rmse:.3f} °C")
print(f"R² score: {r2:.3f}")

mae_train = mean_absolute_error(y_train, model.predict(x_train))
print(f"Training MAE: {mae_train:.3f} °C")
print(f"Testing MAE: {mae:.3f} °C")

# Compare with the previous-temperature baseline
baseline_mae = mean_absolute_error(y_test, x_test["T1_lag1"])
print(f"Baseline MAE: {baseline_mae:.3f} °C")

# Train and evaluate random forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(x_train, y_train)
rf_y_pred = rf_model.predict(x_test)

mae_rf = mean_absolute_error(y_test, rf_y_pred)
mse_rf = mean_squared_error(y_test, rf_y_pred)
rmse_rf = mse_rf ** 0.5
mae_train_rf = mean_absolute_error(y_train, rf_model.predict(x_train))

print(f"Random Forest test MAE: {mae_rf:.3f} °C")
print(f"Random Forest test RMSE: {rmse_rf:.3f} °C")
print(f"Random Forest training MAE: {mae_train_rf:.3f} °C")

# Plot actual and predicted test temperatures
pred = pd.Series(y_pred, index=y_test.index)

plt.figure(figsize=(12, 6))
y_test.iloc[:300].plot(label="Actual T1")
pred.iloc[:300].plot(label="Predicted T1")
plt.xlabel("Time")
plt.ylabel("Temperature (°C)")
plt.title("Temperature prediction")
plt.legend()
plt.tight_layout()
plt.savefig("fig4_prediction.png", dpi=150)
plt.show()

print("Actual test temperatures below 20 °C:", (y_test < 20).sum())
print("Test forecasts below 20 °C:", (y_pred < 20).sum())

# Apply heating rules to the full test period
heating_state = []
previous_state = 0

for temperature in y_pred:
    if temperature < 20:
        previous_state = 1
    elif temperature > 23:
        previous_state = 0

    heating_state.append(previous_state)

heating = pd.Series(heating_state, index=y_test.index)
df.loc[y_test.index, "heating"] = heating

print(heating.value_counts())

# Plot test temperature and heating state
fig, ax1 = plt.subplots(figsize=(12, 6))

line1, = ax1.plot(y_test.index, y_test, color="blue", label="Actual T1")
ax1.set_xlabel("Time")
ax1.set_ylabel("Temperature (°C)")

ax2 = ax1.twinx()
line2 = ax2.step(
    heating.index,
    heating,
    where="post",
    color="red",
    label="Heating state (0 = off, 1 = on)"
)[0]
ax2.set_ylabel("Heating state (0 = off, 1 = on)")
ax2.set_ylim(-0.1, 1.1)
ax2.set_yticks([0, 1])

test_changes = heating.ne(heating.shift(fill_value=0))
for change_time in heating.index[test_changes]:
    ax1.axvline(change_time, color="gray", linestyle="--", alpha=0.5)

ax1.legend([line1, line2], ["Actual T1", "Heating state"], loc="upper left")
plt.title("Indoor temperature and heating state")
fig.autofmt_xdate()
fig.tight_layout()
plt.savefig("fig5_heating_test.png", dpi=150)
plt.show()

# Calculate test-period control measures
test_change_count = test_changes.sum()
test_in_range = y_test.between(20, 23).mean() * 100

print("Test heating changes:", test_change_count)
print(f"Test T1 within 20–23 °C: {test_in_range:.1f}%")

# Optional demonstration on the first 1,000 training rows
jan_x = x.iloc[:1000]
jan_y = y.iloc[:1000]
jan_pred = model.predict(jan_x)
jan_index = jan_y.index

jan_state = []
previous_state = 0

for temperature in jan_pred:
    if temperature < 20:
        previous_state = 1
    elif temperature > 23:
        previous_state = 0

    jan_state.append(previous_state)

jan_heating = pd.Series(jan_state, index=jan_index)

print("Optional first-1,000-row heating states:")
print(jan_heating.value_counts())
print("Forecasts below 20 °C:", (jan_pred < 20).sum())

# Plot the optional training-period demonstration
fig, ax1 = plt.subplots(figsize=(12, 6))

line1, = ax1.plot(jan_index, jan_y, color="blue", label="Actual T1")
ax1.set_xlabel("Time")
ax1.set_ylabel("Temperature (°C)")

ax2 = ax1.twinx()
line2 = ax2.step(
    jan_index,
    jan_heating,
    where="post",
    color="red",
    label="Heating state (0 = off, 1 = on)"
)[0]
ax2.set_ylabel("Heating state (0 = off, 1 = on)")
ax2.set_ylim(-0.1, 1.1)
ax2.set_yticks([0, 1])

jan_changes = jan_heating.ne(jan_heating.shift(fill_value=0))
for change_time in jan_heating.index[jan_changes]:
    ax1.axvline(change_time, color="gray", linestyle="--", alpha=0.5)

ax1.legend([line1, line2], ["Actual T1", "Heating state"], loc="upper left")
plt.title("Optional heating demonstration on training data")
fig.autofmt_xdate()
fig.tight_layout()
plt.savefig("fig6_heating_training_demo.png", dpi=150)
plt.show()

# Calculate optional demonstration measures
jan_change_count = jan_changes.sum()
jan_in_range = jan_y.between(20, 23).mean() * 100

print("January heating changes:", jan_change_count)
print(f"January T1 within 20–23 °C: {jan_in_range:.1f}%")