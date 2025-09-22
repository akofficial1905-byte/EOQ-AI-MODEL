import streamlit as st
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="AI Demand Forecast + EOQ", layout="wide")
st.title("AI Demand Forecasting → EOQ Inventory Optimizer ")

st.markdown("""
Upload monthly sales data (CSV with `date` and `units_sold`) 
or use the bundled **sample dataset**.  
The app forecasts demand and computes **EOQ, safety stock, and reorder point**.
""")

uploaded = st.file_uploader("Upload sales CSV", type=["csv"])
use_sample = st.checkbox("Use sample dataset (sales.csv)", value=True)

if uploaded:
    df = pd.read_csv(uploaded, parse_dates=['date'])
elif use_sample:
    df = pd.read_csv("sales.csv", parse_dates=['date'])
else:
    st.warning("Upload a CSV or enable sample dataset")
    st.stop()

df = df.sort_values('date').reset_index(drop=True)
st.subheader("📊 Data Preview")
st.dataframe(df.tail(12))

# --- Sidebar parameters ---
st.sidebar.header("EOQ Parameters")
S = st.sidebar.number_input("Ordering cost (S)", value=150.0)
H = st.sidebar.number_input("Holding cost (H)", value=5.0)
lead_time = st.sidebar.number_input("Lead time (months)", value=1.0, min_value=0.1)
service_level = st.sidebar.slider("Service Level", 0.5, 0.999, 0.95)
horizon = int(st.sidebar.number_input("Forecast horizon (months)", min_value=1, max_value=36, value=12, step=1))

# --- Forecast (Linear trend) ---
X = np.arange(len(df)).reshape(-1,1)
y = df['units_sold'].values
lr = LinearRegression().fit(X, y)
X_future = np.arange(len(df), len(df)+horizon).reshape(-1,1)
forecast = np.round(lr.predict(X_future)).astype(int)

forecast_index = pd.date_range(start=df['date'].max()+pd.offsets.MonthBegin(1),
                               periods=horizon, freq="MS")
fc_df = pd.DataFrame({'date': forecast_index, 'forecast_units': forecast})

st.subheader(f"🔮 Forecast (next {horizon} months)")
st.dataframe(fc_df)

# --- EOQ Calculations ---
D = forecast.sum()   # annual demand approx
EOQ = sqrt((2*D*S)/H)
avg_monthly = D/12
std_monthly = df['units_sold'].std()

z_map = {0.9:1.2816, 0.95:1.6449, 0.975:1.96, 0.99:2.3263}
z = z_map.get(round(service_level,2), 1.645)

safety_stock = z * std_monthly * sqrt(lead_time)
reorder_point = avg_monthly * lead_time + safety_stock

st.subheader("📦 EOQ & Inventory Metrics")
st.write(f"**Forecasted annual demand (D):** {D:.1f} units")
st.write(f"**EOQ (optimal order quantity):** {EOQ:.1f} units")
st.write(f"**Safety stock:** {safety_stock:.1f} units (service level={service_level})")
st.write(f"**Reorder point:** {reorder_point:.1f} units (lead time={lead_time} months)")

# --- Simple inventory simulation ---
inventory = reorder_point + EOQ
records = []
for _, row in fc_df.iterrows():
    demand = row['forecast_units']
    inventory -= demand
    if inventory <= reorder_point:
        inventory += EOQ
    records.append({'date': row['date'], 'inventory': inventory})

inv_df = pd.DataFrame(records)
st.line_chart(inv_df.set_index('date')['inventory'])

