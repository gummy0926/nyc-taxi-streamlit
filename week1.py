import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
st.title("紐約計程車費率預測")

# -----------------------------
# 資料讀取
# -----------------------------
uploaded_file = st.file_uploader("上傳 NYC Taxi CSV", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("資料預覽")
    st.dataframe(df.head())

    # -----------------------------
    # 篩選條件
    # -----------------------------
    st.sidebar.subheader("篩選條件")
    passenger_count = st.sidebar.slider("乘客人數", int(df['passenger_count'].min()), int(df['passenger_count'].max()), 1)
    df_filtered = df[df['passenger_count'] == passenger_count]
    st.write(f"篩選後資料 ({passenger_count} 人乘客)")
    st.dataframe(df_filtered.head())

    # -----------------------------
    # 圖表
    # -----------------------------
    st.subheader("車費分布")
    fig, ax = plt.subplots()
    ax.hist(df_filtered['fare_amount'], bins=50)
    st.pyplot(fig)

    st.subheader("車費 vs 距離")
    fig2 = px.scatter(df_filtered, x='trip_distance', y='fare_amount', color='passenger_count')
    st.plotly_chart(fig2)

    # -----------------------------
    # 預測模型
    # -----------------------------
    st.subheader("簡單線性迴歸預測")
    X = df_filtered[['trip_distance']]
    y = df_filtered['fare_amount']
    if len(X) > 0:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LinearRegression()
        model.fit(X_train, y_train)

        distance_input = st.number_input("輸入行駛距離 (mile)", min_value=0.0, value=1.0)
        pred_fare = model.predict([[distance_input]])[0]
        st.write(f"預測車費: ${pred_fare:.2f}")
