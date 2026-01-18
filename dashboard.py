import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import dice_ml
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# ==========================================
# 0. Page Configuration
# ==========================================
st.set_page_config(page_title="Telco Retention Dashboard", layout="wide")

# Custom CSS for UI styling
st.markdown("""
<style>
    .risk-high { background-color: #ffcccc; padding: 10px; border-radius: 5px; color: #990000; text-align: center; font-weight: bold;}
    .risk-medium { background-color: #fff3cd; padding: 10px; border-radius: 5px; color: #856404; text-align: center; font-weight: bold;}
    .risk-low { background-color: #ccffcc; padding: 10px; border-radius: 5px; color: #006600; text-align: center; font-weight: bold;}
</style>
""", unsafe_allow_html=True)


# Model Wrapper to fix DiCE data type issues
class ModelWrapper:
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        if isinstance(X, pd.Series): X = X.to_frame().T
        # Force conversion to float to appease XGBoost
        X_numeric = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').fillna(0).astype(float)
        return self.model.predict(X_numeric)

    def predict_proba(self, X):
        if isinstance(X, pd.Series): X = X.to_frame().T
        X_numeric = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').fillna(0).astype(float)
        return self.model.predict_proba(X_numeric)


# ==========================================
# 1. Core Functions
# ==========================================
@st.cache_data
def load_data():
    # ---------------------------------------------------------
    # 修复核心：动态获取当前脚本所在的绝对路径
    # ---------------------------------------------------------
    import os

    # 获取当前脚本 (dashboard_en.py) 所在的文件夹路径
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 拼接出 CSV 的完整绝对路径
    file_path = os.path.join(current_dir, 'WA_Fn-UseC_-Telco-Customer-Churn.csv')

    # 打印路径方便调试 (会在终端显示)
    print(f"DEBUG: 正在尝试读取文件: {file_path}")

    # 检查文件是否存在
    if not os.path.exists(file_path):
        st.error(f"Error: Dataset not found at: {file_path}")
        st.warning("Please verify that 'WA_Fn-UseC_-Telco-Customer-Churn.csv' is in the SAME folder as this script.")
        return None, None, None, None, None

    # 读取文件
    df = pd.read_csv(file_path)

    # --- 下面是原有的预处理代码 (保持不变) ---
    raw_df = df.copy()

    # Fix TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    X = df.drop(['Churn', 'customerID'], axis=1)
    y = df['Churn']

    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_cols = [col for col in X.columns if col not in numerical_cols]

    # Encoding
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
    scaler = StandardScaler()
    X_encoded[numerical_cols] = scaler.fit_transform(X_encoded[numerical_cols])

    return raw_df, X_encoded, y, numerical_cols, scaler


@st.cache_resource
def train_model(X, y):
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, eval_metric='logloss', random_state=42)
    model.fit(X, y)
    return model


# ==========================================
# 2. Main Application Logic
# ==========================================
raw_df, X, y, num_cols, scaler = load_data()

if raw_df is not None:
    model = train_model(X, y)

    # Sidebar: Customer Selection
    st.sidebar.title("🔍 Customer Lookup")

    customer_ids = raw_df['customerID'].tolist()
    # Default to a known churner for demonstration (e.g., Index 13)
    default_index = 13 if len(customer_ids) > 13 else 0
    selected_id = st.sidebar.selectbox("Select or Enter Customer ID:", customer_ids, index=default_index)

    # Get Customer Data
    customer_row_raw = raw_df[raw_df['customerID'] == selected_id].iloc[0]
    idx = raw_df[raw_df['customerID'] == selected_id].index[0]
    customer_row_model = X.iloc[[idx]]

    # ==========================================
    # 3. Dashboard UI
    # ==========================================
    st.title("📊 Telco Customer Retention Dashboard")
    st.markdown("XAI-Driven Churn Prediction System (Powered by XGBoost, SHAP & DiCE)")

    # --- Section 1: Risk Assessment ---
    st.subheader("1. Risk Assessment")

    prob = model.predict_proba(customer_row_model)[0][1]
    prediction = "Churn" if prob > 0.5 else "Retain"

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Prediction Model", value=prediction)
    with col2:
        st.metric(label="Churn Probability", value=f"{prob:.2%}")
    with col3:
        if prob > 0.7:
            st.markdown(f'<div class="risk-high">⚠️ High Risk Alert<br>Immediate Action Required</div>',
                        unsafe_allow_html=True)
        elif prob > 0.5:
            st.markdown(f'<div class="risk-medium">⚠️ Medium Risk<br>Monitor Closely</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="risk-low">✅ Safe (Low Risk)<br>No Action Needed</div>', unsafe_allow_html=True)

    st.divider()

    # --- Section 2: Customer Profile ---
    st.subheader("2. Customer Profile")

    c1, c2, c3, c4 = st.columns(4)
    c1.info(f"**Contract:** {customer_row_raw['Contract']}")
    c2.info(f"**Tenure:** {customer_row_raw['tenure']} Months")
    c3.info(f"**Monthly Charges:** ${customer_row_raw['MonthlyCharges']}")
    c4.info(f"**Internet Service:** {customer_row_raw['InternetService']}")

    with st.expander("View Full Raw Data"):
        st.dataframe(customer_row_raw.to_frame().T)

    st.divider()

    # --- Section 3: XAI Insights ---
    tab1, tab2 = st.tabs(["🧠 Why Churn? (SHAP Analysis)", "💡 Next Best Action (DiCE)"])

    # Tab 1: SHAP
    with tab1:
        st.write(
            "The chart below shows the top features influencing the prediction (Red = Increases Risk, Blue = Decreases Risk):")

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(customer_row_model)

        fig, ax = plt.subplots(figsize=(10, 5))
        feature_names = X.columns
        importance = pd.DataFrame({
            'Feature': feature_names,
            'SHAP Value': shap_values[0]
        }).sort_values(by='SHAP Value', key=abs, ascending=False).head(10)

        colors = ['red' if x > 0 else 'blue' for x in importance['SHAP Value']]
        plt.barh(importance['Feature'], importance['SHAP Value'], color=colors)
        plt.xlabel("Impact on Churn Risk (SHAP Value)")
        plt.title("Top 10 Risk Drivers for this Customer")
        plt.gca().invert_yaxis()
        st.pyplot(fig)

        st.markdown("""
        **Interpretation:**
        * **Red Bars:** Factors pushing the customer towards leaving (e.g., Month-to-month contract).
        * **Blue Bars:** Factors keeping the customer loyal (e.g., Long Tenure).
        """)

    # Tab 2: DiCE
    with tab2:
        if prob < 0.5:
            st.success("🎉 This customer is currently Safe (Low Risk). No retention strategy required.")
        else:
            st.write(
                "Generating **Counterfactual Explanations**... This calculates the minimal changes needed to retain the customer.")

            # Setup DiCE
            d = dice_ml.Data(dataframe=pd.concat([X, y], axis=1), continuous_features=num_cols, outcome_name='Churn')
            m = dice_ml.Model(model=ModelWrapper(model), backend="sklearn")
            exp = dice_ml.Dice(d, m, method="random")

            try:
                # Generate CFs
                with st.spinner('Calculating Next Best Action...'):
                    dice_exp = exp.generate_counterfactuals(
                        customer_row_model, total_CFs=3, desired_class=0, features_to_vary="all"
                    )

                cf_df = dice_exp.cf_examples_list[0].final_cfs_df

                st.markdown("#### 🎯 AI Recommended Retention Plans:")
                st.write(
                    "Changing the customer's status to any of the following scenarios will reduce Churn Probability to near 0%:")

                st.dataframe(cf_df)

                st.info("""
                **How to use this:**
                * Each row is a suggested 'Offer' or 'Change'.
                * Identify which columns differ from the original profile.
                * **Example:** If 'Contract_Two year' changes from 0 to 1, the action is: **"Offer a 2-Year Contract upgrade."**
                """)

            except Exception as e:
                st.error(f"Could not generate suggestions: {e}")