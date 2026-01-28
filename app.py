import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import StackingClassifier

# -------------------------------------------------
# PAGE CONFIG & HEADER
# -------------------------------------------------
st.set_page_config(page_title="Smart House Price System", layout="wide")

st.title("🎯 Smart House Price Decision System – Stacking Model")
st.markdown(
    "This system uses a **Stacking Ensemble Machine Learning model** to classify houses "
    "as **High Price** or **Low Price** by combining multiple ML models for better decision making."
)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("kc_house_data.csv")
    df.drop(columns=["date"], inplace=True)
    return df

df = load_data()

# -------------------------------------------------
# TARGET CONVERSION (MATCHES TRAINING CODE)
# -------------------------------------------------
median_price = df["price"].median()
df["price_category"] = (df["price"] > median_price).astype(int)

features = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "condition", "grade", "yr_built"
]

X = df[features]
y = df["price_category"]

# -------------------------------------------------
# TRAIN–TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------------------------
# SCALING
# -------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------------------------
# STACKING MODEL (SAME AS TRAINING)
# -------------------------------------------------
base_models = [
    ("lr", LogisticRegression(max_iter=10000)),
    ("dt", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("knn", KNeighborsClassifier(n_neighbors=5))
]

meta_model = LogisticRegression(max_iter=10000)

stack_model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)

stack_model.fit(X_train, y_train)

# -------------------------------------------------
# SIDEBAR – USER INPUTS
# -------------------------------------------------
st.sidebar.header("🏠 House Details")

bedrooms = st.sidebar.number_input("Number of Bedrooms", 1, 10, 3)
bathrooms = st.sidebar.number_input("Number of Bathrooms", 1.0, 5.0, 2.0)
sqft_living = st.sidebar.number_input("Living Area (sqft)", 300, 10000, 1500)
sqft_lot = st.sidebar.number_input("Lot Area (sqft)", 500, 50000, 4000)
floors = st.sidebar.number_input("Number of Floors", 1, 3, 1)
condition = st.sidebar.selectbox("Condition of House (1–5)", [1, 2, 3, 4, 5])
grade = st.sidebar.selectbox("Grade of House", list(range(1, 14)))
year_built = st.sidebar.number_input("Year Built", 1900, 2023, 2000)

input_data = np.array([[
    bedrooms, bathrooms, sqft_living, sqft_lot,
    floors, condition, grade, year_built
]])

input_scaled = scaler.transform(input_data)

# -------------------------------------------------
# MODEL ARCHITECTURE DISPLAY
# -------------------------------------------------
st.markdown("## 🏗️ Model Architecture (Stacking)")
st.info(
    """
**Base Models Used:**
- Logistic Regression  
- Decision Tree  
- K-Nearest Neighbors (KNN)  

**Meta Model Used:**
- Logistic Regression
"""
)

# -------------------------------------------------
# PREDICTION BUTTON
# -------------------------------------------------
if st.button("🔘 Check House Price Category (Stacking Model)"):

    # Base model predictions
    lr_pred = base_models[0][1].fit(X_train, y_train).predict(input_scaled)[0]
    dt_pred = base_models[1][1].fit(X_train, y_train).predict(input_scaled)[0]
    knn_pred = base_models[2][1].fit(X_train, y_train).predict(input_scaled)[0]

    # Final stacking prediction
    final_pred = stack_model.predict(input_scaled)[0]
    confidence = stack_model.predict_proba(input_scaled)[0][1] * 100

    # -------------------------------------------------
    # OUTPUT SECTION
    # -------------------------------------------------
    st.markdown("## 📊 Prediction Result")

    if final_pred == 1:
        st.success("🟢 **High Price House**")
    else:
        st.error("🔴 **Low Price House**")

    st.markdown("### 📊 Base Model Predictions")
    st.write(f"Logistic Regression → {'High Price' if lr_pred else 'Low Price'}")
    st.write(f"Decision Tree → {'High Price' if dt_pred else 'Low Price'}")
    st.write(f"KNN → {'High Price' if knn_pred else 'Low Price'}")

    st.markdown("### 🧠 Final Stacking Decision")
    st.write("High Price" if final_pred else "Low Price")
    st.write(f"📈 **Confidence Score:** {confidence:.2f}%")

    # -------------------------------------------------
    # BUSINESS EXPLANATION (MANDATORY)
    # -------------------------------------------------
    st.markdown("## 💼 Business Explanation")
    st.info(
        f"Based on house size, construction quality, age of the property, and combined predictions "
        f"from multiple machine learning models, the house is **{'likely' if final_pred else 'unlikely'} "
        f"to fall into the high-price category. Therefore, the stacking model predicts "
        f"**{'High Price' if final_pred else 'Low Price'}**."
    )
