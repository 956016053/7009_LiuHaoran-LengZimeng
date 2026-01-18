import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
import dice_ml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix, \
    roc_curve


# ==========================================
# 0. 定义模型包装器 (Wrapper)
# ==========================================
class ModelWrapper:
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        # 确保输入是 DataFrame 并且是纯数值
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        # 将布尔值 True/False 强转为 1/0，再转 float
        X_numeric = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').fillna(0).astype(float)
        return self.model.predict(X_numeric)

    def predict_proba(self, X):
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        X_numeric = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').fillna(0).astype(float)
        return self.model.predict_proba(X_numeric)


# ==========================================
# 1. 数据加载与预处理
# ==========================================
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 请确保 'WA_Fn-UseC_-Telco-Customer-Churn.csv' 文件在当前目录下。")
    exit()

# 数据清洗
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

X = df.drop('Churn', axis=1)
y = df['Churn']
X = X.drop('customerID', axis=1)

numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_cols = [col for col in X.columns if col not in numerical_cols]

# 【关键修复】：指定 dtype=int，防止生成 True/False 导致后面报错
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)

# 标准化
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# ==========================================
# 2. 模型构建 (XGBoost)
# ==========================================
model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    random_state=42,
    eval_metric='logloss'
)

print("\nTraining XGBoost Model...")
model.fit(X_train, y_train)

# ==========================================
# 3. 性能评估 (恢复画图)
# ==========================================
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print("\n=== Model Performance Metrics ===")
print(f"Accuracy:  {acc:.4f}")
print(f"AUC-ROC:   {auc:.4f}")

# 图1：混淆矩阵
print("Displaying Confusion Matrix...")
plt.figure(figsize=(6, 5))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# 图2：ROC 曲线
print("Displaying ROC Curve...")
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve")
plt.legend()
plt.show()

# ==========================================
# 4. XAI Part 1: SHAP (恢复画图)
# ==========================================
print("\nGenerating SHAP Global Explanation...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# 图3：SHAP 摘要图
print("Displaying SHAP Summary Plot...")
plt.figure()
shap.summary_plot(shap_values, X_test, show=True)

# ==========================================
# 5. XAI Part 2: DiCE (修复版)
# ==========================================
print("\nGenerating DiCE Counterfactuals...")

# 准备 DiCE 数据
X_train_dice = X_train.copy()
y_train_dice = y_train.copy()
d = dice_ml.Data(dataframe=pd.concat([X_train_dice, y_train_dice], axis=1),
                 continuous_features=numerical_cols,
                 outcome_name='Churn')

# 初始化 DiCE
m = dice_ml.Model(model=ModelWrapper(model), backend="sklearn")
exp = dice_ml.Dice(d, m, method="random")

# 找一个高风险客户
high_risk_indices = np.where((y_pred == 1) & (y_test == 1))[0]

if len(high_risk_indices) > 0:
    target_idx = high_risk_indices[0]
    query_instance = X_test.iloc[[target_idx]]

    print(f"Selected Customer Index: {target_idx}")

    try:
        # 生成反事实
        dice_exp = exp.generate_counterfactuals(
            query_instance,
            total_CFs=3,
            desired_class=0,
            features_to_vary="all"
        )

        print("\n✅ Counterfactual Examples Generated Successfully!")
        print("以下是建议修改的特征 (从 Churn=1 变为 Churn=0):")

        # 只显示最后的结果表格
        print(dice_exp.cf_examples_list[0].final_cfs_df)

    except Exception as e:
        print(f"\n❌ DiCE Generation Failed: {e}")
        import traceback

        traceback.print_exc()
else:
    print("No suitable high-risk customer found.")

print("\nProject Code Execution Completed.")