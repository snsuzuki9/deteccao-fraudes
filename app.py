import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ---------------- CONFIG ----------------

st.set_page_config(
    page_title="ML Fraud Dashboard",
    layout="wide"
)

st.title("🚀 Machine Learning Fraud Dashboard")

# ---------------- LOAD DATA ----------------

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

with st.spinner("Carregando dataset..."):
    df = pd.read_csv(url)

df["Amount"] = np.log1p(df["Amount"])

st.subheader("Dataset")

col1,col2,col3 = st.columns(3)

col1.metric("Linhas", f"{len(df):,}")
col2.metric("Colunas", df.shape[1])
col3.metric(
    "Fraudes %",
    f"{df['Class'].mean()*100:.3f}%"
)

# ---------------- TECHNIQUES ----------------

st.subheader("🧠 Técnicas Utilizadas")

techniques = pd.DataFrame({

"Técnica":[
"StandardScaler",
"SMOTE",
"Logistic Regression",
"Random Forest",
"XGBoost",
"GridSearchCV",
"SHAP Explainability"
],

"Descrição":[
"Normalização das variáveis",
"Balanceamento da classe minoritária",
"Modelo linear interpretável",
"Ensemble baseado em árvores",
"Gradient Boosting avançado",
"Otimização de hiperparâmetros",
"Explicação das previsões do modelo"
]

})

st.dataframe(techniques,use_container_width=True)

# ---------------- SPLIT ----------------

X = df.drop("Class",axis=1)
y = df["Class"]

x_train,x_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

# ---------------- SMOTE ----------------

smote = SMOTE(random_state=42)

x_train_res,y_train_res = smote.fit_resample(
    x_train,
    y_train
)

# ---------------- LOGISTIC ----------------

pipe = Pipeline([

("scaler",StandardScaler()),

("model",LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
))

])

pipe.fit(
    x_train_res,
    y_train_res
)

y_pred_lr = pipe.predict(x_test)
y_prob_lr = pipe.predict_proba(x_test)[:,1]

# ---------------- RANDOM FOREST ----------------

rf = RandomForestClassifier(

n_estimators=200,
max_depth=15,
min_samples_leaf=5,
class_weight="balanced",
n_jobs=-1,
random_state=42

)

rf.fit(
    x_train_res,
    y_train_res
)

y_pred_rf = rf.predict(x_test)
y_prob_rf = rf.predict_proba(x_test)[:,1]

# ---------------- XGBOOST ----------------

scale_pos_weight = y_train.value_counts()[0]/y_train.value_counts()[1]

xgb = XGBClassifier(

n_estimators=300,
max_depth=5,
learning_rate=0.05,
subsample=0.8,
colsample_bytree=0.8,
scale_pos_weight=scale_pos_weight,
eval_metric="logloss",
random_state=42

)

xgb.fit(
    x_train_res,
    y_train_res
)

y_pred_xgb = xgb.predict(x_test)
y_prob_xgb = xgb.predict_proba(x_test)[:,1]

# ---------------- GRID SEARCH ----------------

with st.spinner("Executando GridSearchCV..."):

    param_grid = {

        "max_depth":[3,5],
        "n_estimators":[100,200]

    }

    grid = GridSearchCV(

        XGBClassifier(
            eval_metric="logloss",
            random_state=42
        ),

        param_grid,

        scoring="recall",

        cv=3,

        n_jobs=-1

    )

    grid.fit(
        x_train_res,
        y_train_res
    )

# ---------------- METRICS ----------------

def metrics(y_true,y_pred,y_prob):

    return {

        "AUC":roc_auc_score(y_true,y_prob),

        "Precision":precision_score(y_true,y_pred),

        "Recall":recall_score(y_true,y_pred),

        "F1":f1_score(y_true,y_pred)

    }

results = {

"Logistic Regression":metrics(
    y_test,
    y_pred_lr,
    y_prob_lr
),

"Random Forest":metrics(
    y_test,
    y_pred_rf,
    y_prob_rf
),

"XGBoost":metrics(
    y_test,
    y_pred_xgb,
    y_prob_xgb
)

}

# ---------------- RANKING ----------------

ranking = pd.DataFrame(results).T

ranking["Score"] = (

ranking["AUC"]*0.35 +

ranking["F1"]*0.30 +

ranking["Recall"]*0.20 +

ranking["Precision"]*0.15

)

ranking = ranking.sort_values(
    "Score",
    ascending=False
)

# ---------------- SHOW RANKING ----------------

st.subheader("🏆 Ranking Completo")

st.dataframe(
    ranking.style.format("{:.4f}"),
    use_container_width=True
)

winner = ranking.index[0]

st.success(
    f"Melhor Modelo Geral: {winner}"
)

# ---------------- RANK EXPLANATION ----------------

st.subheader("📖 Explicação do Ranking")

for model in ranking.index:

    row = ranking.loc[model]

    st.markdown(f"""
### {model}

**Motivo do posicionamento**

- AUC ROC: **{row['AUC']:.4f}**
- Precision: **{row['Precision']:.4f}**
- Recall: **{row['Recall']:.4f}**
- F1 Score: **{row['F1']:.4f}**
- Score Final: **{row['Score']:.4f}**

O ranking considera:

- **35% AUC ROC** → separação global.
- **30% F1 Score** → equilíbrio geral.
- **20% Recall** → captura fraudes.
- **15% Precision** → reduz falsos positivos.

""")

# ---------------- REPORTS ----------------

st.subheader("📄 Classification Reports")

tab1,tab2,tab3 = st.tabs([
"Logistic",
"RandomForest",
"XGBoost"
])

with tab1:

    st.text(
        classification_report(
            y_test,
            y_pred_lr
        )
    )

with tab2:

    st.text(
        classification_report(
            y_test,
            y_pred_rf
        )
    )

with tab3:

    st.text(
        classification_report(
            y_test,
            y_pred_xgb
        )
    )

# ---------------- ROC ----------------

st.subheader("📈 ROC Curves")

fig1,ax1 = plt.subplots(figsize=(10,6))

for name,prob in [

("LR",y_prob_lr),

("RF",y_prob_rf),

("XGB",y_prob_xgb)

]:

    fpr,tpr,_ = roc_curve(
        y_test,
        prob
    )

    auc = roc_auc_score(
        y_test,
        prob
    )

    ax1.plot(
        fpr,
        tpr,
        label=f"{name} AUC={auc:.4f}"
    )

ax1.legend()

ax1.set_title("ROC Curve")

st.pyplot(fig1)

# ---------------- PR CURVE ----------------

st.subheader("📈 Precision Recall Curve")

fig2,ax2 = plt.subplots(figsize=(10,6))

for name,prob in [

("LR",y_prob_lr),

("RF",y_prob_rf),

("XGB",y_prob_xgb)

]:

    precision,recall,_ = precision_recall_curve(
        y_test,
        prob
    )

    ax2.plot(
        recall,
        precision,
        label=name
    )

ax2.legend()

ax2.set_title("Precision Recall Curve")

st.pyplot(fig2)

# ---------------- FEATURE IMPORTANCE ----------------

st.subheader("🌲 XGBoost Feature Importance")

fig3,ax3 = plt.subplots(figsize=(12,5))

importances = xgb.feature_importances_

ax3.bar(
    X.columns,
    importances
)

ax3.tick_params(
    axis='x',
    rotation=90
)

st.pyplot(fig3)

# ---------------- GRIDSEARCH ----------------

st.subheader("⚙ GridSearchCV")

st.json(
    grid.best_params_
)

# ---------------- SHAP ----------------

st.subheader("🔍 SHAP Explainability")

with st.spinner("Calculando SHAP..."):

    explainer = shap.TreeExplainer(xgb)

    shap_values = explainer.shap_values(
        x_test.iloc[:500]
    )

st.write("SHAP Summary Plot")

fig4 = plt.figure()

shap.summary_plot(
    shap_values,
    x_test.iloc[:500],
    show=False
)

st.pyplot(fig4)

st.write("SHAP Bar Plot")

fig5 = plt.figure()

shap.summary_plot(
    shap_values,
    x_test.iloc[:500],
    plot_type="bar",
    show=False
)

st.pyplot(fig5)

st.success("Dashboard carregado com sucesso.")
