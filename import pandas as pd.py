import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
df = pd.read_csv('KAG_energydata_complete.csv', parse_dates=['date'], index_col='date')

print(df.shape)
print(df.isna().sum().sum()) #How many missing values are there in each column?
df = df.sort_index() #Sort the data by date
#Tidsfeatures
print(df.columns.tolist())

df["hour"] = df.index.hour
df["day"] = df.index.day

df["dayofweek"] = df.index.dayofweek 
#What is the distribution of the data by ofdayweek?
df["weekend"] = (df["dayofweek"] >= 5).astype(int)
# Lag-featuers

df["T1_lag1"] = df["T1"].shift(1)
df["T_out_lag1"] = df["T_out"].shift(1)
df = df.dropna() #Drop the missing values created by the lag features

print(df["hour"].value_counts() ) #What is the distribution of the data by hour?

print(df["weekend"].value_counts()) #What is the distribution of the data by weekend?

import seaborn as sns   # kör "pip install seaborn" i terminalen om det saknas

# Figur 1: temperatur inne och ute
df[["T1", "T_out"]].plot(figsize=(12, 6), title="Indoor and outdoor temperature")
plt.ylabel("°C")
plt.savefig("fig1_temperatur.png", dpi=150)
plt.show()

# Figur 2: fördelning av Appliances
df["Appliances"].plot(kind="hist", bins=50, figsize=(8, 5), title="Distribution of appliance energy use")
plt.xlabel("Wh")
plt.savefig("fig2_appliances.png", dpi=150)
plt.show()

# Figur 3: korrelationsmatris
corr = df[["T1", "T_out", "Appliances"]].corr()
print(corr)
sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix")
plt.savefig("fig3_korrelation.png", dpi=150)
plt.show()

# Spara den rensade datan
df.to_csv("cleaned_data.csv")

y = df["T1"]
x = df[["T_out", "hour", "dayofweek", "weekend", "T1_lag1", "T_out_lag1"]]
print(x.head())
print(y.head())

split_index = int(len(df) * 0.8)
x_train = x.iloc[:split_index]
x_test = x.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)

print(x_train.head())
print(x_test.head())
print(y_train.head())
print(y_test.head())

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  


model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)
MSE = mean_squared_error(y_test, y_pred)
rmse = MSE ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.3f} °C")
print(f"Mean Squared Error: {MSE:.3f}")
print(f"R^2 Score: {r2:.3f}")
print(f"RMSE: {rmse:.3f} °C")


mae_train = mean_absolute_error(y_train, model.predict(x_train))
#y_pred = model.predict(x_test)
mae_test = mean_absolute_error(y_test, y_pred)
scores = {
"MAE on training set": f"{mae_train:.3f} °C",  
"MAE on testing set": f"{mae_test:.3f} °C"
}
print(scores)

baseline_mae = mean_absolute_error(y_test, x_test["T1_lag1"])
print(f"Baslinje MAE: {baseline_mae:.3f} °C")

from sklearn.ensemble import RandomForestRegressor
rf_model = RandomForestRegressor(n_estimators=100,random_state=42)
rf_model.fit(x_train, y_train)
rf_y_pred = rf_model.predict(x_test)

MAE_rf = mean_absolute_error(y_test, rf_y_pred)
MSE_rf = mean_squared_error(y_test, rf_y_pred)
rmse_rf = MSE_rf ** 0.5
MAE_train_rf = mean_absolute_error(y_train, rf_model.predict(x_train))

#print("Random Forest Regressor model created.")

print(f"RF:MAE (test) {MAE_rf:.3f} °C")
print(f"RF RMSE(test) {rmse_rf:.3f} °C")
print(f"RF MAE (train): {MAE_train_rf:.3f} °C")

plt.figure(figsize=(12, 6))
y_test.iloc[:300].plot(label="True T1", marker="o")
pred = pd.Series(y_pred, index=y_test.index)
pred.iloc[:300].plot(label="Predicted T1")

plt.xlabel("Time")
plt.ylabel("°C")
plt.title("Temperature Prediction")
plt.legend()
plt.savefig("fig4_predction.png",dpi=150)

print (y_test.min(), y_test.max())
print (y_test.min(), y_test.max())
print ((y_pred <20).sum())
print ((y_pred <23).sum())
plt.show()

heating_state = []
previous_state = 0

for temperature in y_pred:
    if temperature < 20:
        previous_state = 1
    elif temperature > 23:
        previous_state = 0
    heating_state.append(previous_state)      # inne i loopen

heating = pd.Series(heating_state, index=y_test.index)    # efter loopen
df.loc[y_test.index, "heating"] = heating

print(heating.value_counts())
print(df.loc[y_test.index, ["T1", "heating"]].head(20))
print(df.loc[y_test.index, ["T1", "heating"]].tail(20))

# Task 2-plotten (sant mot förutsagt)
plt.figure(figsize=(12, 6))
y_test.iloc[:300].plot(label="True T1")
pred = pd.Series(y_pred, index=y_test.index)
pred.iloc[:300].plot(label="Predicted T1")
plt.xlabel("Time")
plt.ylabel("°C")
plt.title("Temperature Prediction")
plt.legend()
plt.savefig("fig4_prediction.png", dpi=150)
plt.show()
fig, ax1 = plt.subplots(figsize=(12, 6))

ax1.plot(
    y_test.index[:300],
    y_test.iloc[:300],
    label="Actual T1"
)
ax1.set_ylabel("Temperature (°C)")
ax1.set_xlabel("Time")

ax2 = ax1.twinx()
ax2.step(
    heating.index[:300],
    heating.iloc[:300],
    where="post",
    color="red",
    label="Heating state"
)
ax2.set_ylabel("Heating state (0 = off, 1 = on)")

plt.title("Indoor temperature and heating state")
plt.savefig("fig5_heating.png", dpi=150)
plt.show()

jan_pred = model.predict(x.iloc[:1000])
jan_index = y.index[:1000]

jan_state = []
previous_state = 0

for temperature in jan_pred:
    if temperature < 20:
        previous_state = 1
    elif temperature > 23:
        previous_state = 0
    jan_state.append(previous_state)

jan_heating = pd.Series(jan_state, index=jan_index)

print(jan_heating.value_counts())
print((jan_pred < 20).sum())
