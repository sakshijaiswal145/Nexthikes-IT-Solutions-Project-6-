import streamlit as st
import pickle
import pandas as pd
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Sales Forecast Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load trained model
model = pickle.load(open("sales_model.pkl", "rb"))

# ==========================================
# HEADER
# ==========================================
st.title("📊 Pharmaceutical Store Sales Forecast Dashboard")
st.markdown("AI-powered store sales prediction using Machine Learning")

# ==========================================
# SIDEBAR INPUTS
# ==========================================
st.sidebar.title("⚙ Input Parameters")

# -------- Store Info --------
st.sidebar.header("🏪 Store Information")

store = st.sidebar.number_input("Store ID", min_value=1)

dayofweek = st.sidebar.selectbox(
    "Day Of Week",
    [1, 2, 3, 4, 5, 6, 7]
)

open_status = st.sidebar.selectbox(
    "Store Status",
    ["Closed", "Open"]
)
open_store = 1 if open_status == "Open" else 0

# -------- Promotion --------
st.sidebar.header("🎯 Promotion Information")

promo_choice = st.sidebar.selectbox(
    "Promotion Running",
    ["No", "Yes"]
)
promo = 1 if promo_choice == "Yes" else 0

promo2_choice = st.sidebar.selectbox(
    "Promo2 Active",
    ["No", "Yes"]
)
promo2 = 1 if promo2_choice == "Yes" else 0

promo2sinceweek = st.sidebar.number_input(
    "Promo2 Since Week",
    min_value=0
)

promo2sinceyear = st.sidebar.number_input(
    "Promo2 Since Year",
    min_value=0
)

promointerval = st.sidebar.number_input(
    "Promo Interval",
    min_value=0
)

# -------- Holiday --------
st.sidebar.header("🎉 Holiday Information")

stateholiday = st.sidebar.selectbox(
    "State Holiday",
    [0, 1]
)

schoolholiday = st.sidebar.selectbox(
    "School Holiday",
    [0, 1]
)

# -------- Store Configuration --------
st.sidebar.header("🏬 Store Configuration")

storetype_map = {
    "Type A": 0,
    "Type B": 1,
    "Type C": 2,
    "Type D": 3
}

storetype_choice = st.sidebar.selectbox(
    "Store Type",
    list(storetype_map.keys())
)
storetype = storetype_map[storetype_choice]


assortment_map = {
    "Basic": 0,
    "Extended": 1,
    "Extra": 2
}

assortment_choice = st.sidebar.selectbox(
    "Assortment Type",
    list(assortment_map.keys())
)
assortment = assortment_map[assortment_choice]

# -------- Competition --------
st.sidebar.header("📍 Competition Information")

competitiondistance = st.sidebar.number_input(
    "Competition Distance",
    min_value=0.0
)

competitionopensincemonth = st.sidebar.number_input(
    "Competition Open Since Month",
    min_value=0
)

competitionopensinceyear = st.sidebar.number_input(
    "Competition Open Since Year",
    min_value=0
)

# -------- Date --------
st.sidebar.header("📅 Date Information")

year = st.sidebar.number_input(
    "Year",
    value=2015
)

month = st.sidebar.selectbox(
    "Month",
    [1,2,3,4,5,6,7,8,9,10,11,12]
)

day = st.sidebar.number_input(
    "Day",
    min_value=1,
    max_value=31
)

weekday = st.sidebar.selectbox(
    "Weekday",
    [1,2,3,4,5,6,7]
)

week = st.sidebar.number_input(
    "Week Number",
    min_value=1
)

weekend_choice = st.sidebar.selectbox(
    "Weekend",
    ["No", "Yes"]
)
isweekend = 1 if weekend_choice == "Yes" else 0


# ==========================================
# TABS
# ==========================================
tab1, tab2, tab3 = st.tabs(
    ["📈 Prediction", "📊 Model Insights", "ℹ About Project"]
)

# ==========================================
# TAB 1 : PREDICTION
# ==========================================
with tab1:

    st.subheader("Predict Store Sales")

    if st.button("🔮 Predict Sales"):

        data = pd.DataFrame({

            "Store":[store],
            "DayOfWeek":[dayofweek],
            "Open":[open_store],
            "Promo":[promo],
            "StateHoliday":[stateholiday],
            "SchoolHoliday":[schoolholiday],
            "StoreType":[storetype],
            "Assortment":[assortment],
            "CompetitionDistance":[competitiondistance],
            "CompetitionOpenSinceMonth":[competitionopensincemonth],
            "CompetitionOpenSinceYear":[competitionopensinceyear],
            "Promo2":[promo2],
            "Promo2SinceWeek":[promo2sinceweek],
            "Promo2SinceYear":[promo2sinceyear],
            "PromoInterval":[promointerval],
            "Year":[year],
            "Month":[month],
            "Day":[day],
            "Weekday":[weekday],
            "Week":[week],
            "IsWeekend":[isweekend]

        })

        prediction = model.predict(data)
        sales = prediction[0]

        # KPI Cards
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Sales",
            f"₹ {sales:,.2f}"
        )

        col2.metric(
            "Store ID",
            store
        )

        col3.metric(
            "Promotion",
            promo_choice
        )

        # Chart
        st.subheader("Sales Forecast")

        fig = px.bar(
            x=["Predicted Sales"],
            y=[sales],
            title="Estimated Revenue"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==========================================
# TAB 2 : MODEL INSIGHTS
# ==========================================
with tab2:

    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "R² Score",
        "95.16%"
    )

    col2.metric(
        "MAE",
        "492.58"
    )

    col3.metric(
        "RMSE",
        "845.51"
    )

    st.markdown("### Top Important Features")

    feature_data = pd.DataFrame({

        "Feature":[
            "Open",
            "CompetitionDistance",
            "Store",
            "Promo",
            "CompetitionYear",
            "CompetitionMonth"
        ],

        "Importance":[
            0.45,
            0.10,
            0.09,
            0.07,
            0.04,
            0.03
        ]
    })

    fig2 = px.bar(
        feature_data,
        x="Feature",
        y="Importance",
        title="Feature Importance"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


# ==========================================
# TAB 3 : ABOUT PROJECT
# ==========================================
with tab3:

    st.subheader("Project Overview")

    st.write("""
    This project predicts pharmaceutical store sales using historical data
    and machine learning.

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Random Forest Regressor
    - Streamlit
    - Plotly

    ### Model Used

    Random Forest Regressor

    ### Business Goal

    Predict daily store sales to improve:

    - Inventory planning
    - Marketing strategy
    - Revenue forecasting
    - Business decision making
    """)


# ==========================================
# FOOTER
# ==========================================
st.markdown("---")

st.markdown(
    "Built with ❤️ using Python | Streamlit | Machine Learning"
)