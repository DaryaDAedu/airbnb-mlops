import streamlit as st
import pandas as pd

st.set_page_config(page_title="Price Prediction Monitoring", layout="wide")
st.title("Анализ предсказаний стоимости жилья")
st.write("Сравнение базовой и новой выборок предсказаний модели.")

baseline_file = st.file_uploader(
    "Загрузите базовую выборку (CSV)",
    type="csv",
    key="baseline"
)

new_file = st.file_uploader(
    "Загрузите новую выборку (CSV)",
    type="csv",
    key="new"
)

if baseline_file is not None and new_file is not None:
    baseline = pd.read_csv(baseline_file)
    new = pd.read_csv(new_file)

    if "prediction" not in baseline.columns or "prediction" not in new.columns:
        st.error("В обоих CSV должен быть столбец 'prediction'.")
        st.stop()

    baseline_pred = pd.to_numeric(
        baseline["prediction"], errors="coerce"
    ).dropna()

    new_pred = pd.to_numeric(
        new["prediction"], errors="coerce"
    ).dropna()

    if baseline_pred.empty or new_pred.empty:
        st.error("Нет корректных числовых предсказаний.")
        st.stop()

    min_price = float(min(baseline_pred.min(), new_pred.min()))
    max_price = float(max(baseline_pred.max(), new_pred.max()))

    price_range = st.sidebar.slider(
        "Диапазон прогнозируемых цен",
        min_value=min_price,
        max_value=max_price,
        value=(min_price, max_price)
    )
    baseline_pred = baseline_pred[baseline_pred.between(*price_range)]
    new_pred = new_pred[new_pred.between(*price_range)]

    if baseline_pred.empty or new_pred.empty:
        st.warning("В выбранном диапазоне нет данных для обеих выборок.")
        st.stop()

    st.header("Статистика предсказаний")
    stats = pd.DataFrame({
        "Baseline": baseline_pred.describe(),
        "New": new_pred.describe()
    })
    st.dataframe(stats)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Объектов в базовой выборке", len(baseline_pred))
        st.metric("Средний прогноз (Baseline)", f"{baseline_pred.mean():,.2f}")
    with col2:
        st.metric("Объектов в новой выборке", len(new_pred))
        st.metric("Средний прогноз (New)", f"{new_pred.mean():,.2f}")

    st.subheader("Распределение предсказаний")
    bins = pd.interval_range(
        start=min(baseline_pred.min(), new_pred.min()) - 0.01,
        end=max(baseline_pred.max(), new_pred.max()) + 0.01,
        periods=20
    )
    chart_data = pd.DataFrame({
        "Baseline": pd.cut(baseline_pred, bins=bins).value_counts(sort=False),
        "New": pd.cut(new_pred, bins=bins).value_counts(sort=False)
    })
    chart_data.index = chart_data.index.astype(str)
    st.bar_chart(chart_data)

    st.subheader("Средняя и медианная стоимость")
    stats_chart = pd.DataFrame({
        "Baseline": [baseline_pred.mean(), baseline_pred.median()],
        "New": [new_pred.mean(), new_pred.median()]
    }, index=["Среднее", "Медиана"])
    st.bar_chart(stats_chart)
    difference = new_pred.mean() - baseline_pred.mean()
    st.metric("Разница средних значений", f"{difference:+,.2f}")

else:
    st.info("Загрузите два CSV-файла для анализа.")
