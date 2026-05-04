import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

st.set_page_config(page_title="ModelVerse AI", layout="wide")

st.title("🤖 ModelVerse AI - ML Dashboard")

# -------------------------------
# Load Default Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("Social_Network_Ads.csv")

default_df = load_data()

# -------------------------------
# Upload Option
# -------------------------------
file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if file:
    df = pd.read_csv(file)
else:
    st.info("Using default dataset: Social_Network_Ads.csv")
    df = default_df.copy()

st.write("### Dataset Preview", df.head())

# -------------------------------
# Preprocessing
# -------------------------------
if "User ID" in df.columns:
    df = df.drop(columns=["User ID"])

target = st.selectbox("Select Target Column", df.columns, index=len(df.columns)-1)

X = df.drop(columns=[target])
y = df[target]

# Encode categorical
X = pd.get_dummies(X, drop_first=True)

# -------------------------------
# Split & Scale
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# Problem Type
# -------------------------------
problem_type = st.selectbox(
    "Select Problem Type",
    ["Classification", "Regression", "Clustering"]
)

results = {}

# -------------------------------
# CLASSIFICATION (Best for your dataset)
# -------------------------------
if problem_type == "Classification":

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier()
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[name] = {
            "Accuracy": accuracy_score(y_test, preds)
        }

    result_df = pd.DataFrame(results).T

    st.write("### 📊 Classification Results")
    st.dataframe(result_df)

    # Plot
    fig, ax = plt.subplots()
    result_df["Accuracy"].plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison")
    st.pyplot(fig)

    # Feature Importance (only valid here)
    st.write("### 🔍 Feature Importance (Random Forest)")
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)

    importance = pd.Series(rf.feature_importances_, index=X.columns)
    importance = importance.sort_values(ascending=False)

    fig2, ax2 = plt.subplots()
    importance.plot(kind="barh", ax=ax2)
    st.pyplot(fig2)

# -------------------------------
# REGRESSION
# -------------------------------
elif problem_type == "Regression":

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso()
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[name] = {
            "R2 Score": r2_score(y_test, preds),
            "MAE": mean_absolute_error(y_test, preds)
        }

    result_df = pd.DataFrame(results).T

    st.write("### 📊 Regression Results")
    st.dataframe(result_df)

    fig, ax = plt.subplots()
    result_df["R2 Score"].plot(kind="bar", ax=ax)
    st.pyplot(fig)

# -------------------------------
# CLUSTERING
# -------------------------------
elif problem_type == "Clustering":

    k = st.slider("Select number of clusters", 2, 10, 3)

    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(X)

    df["Cluster"] = clusters

    st.write("### Clustered Data", df.head())

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X)

    fig, ax = plt.subplots()
    scatter = ax.scatter(reduced[:, 0], reduced[:, 1], c=clusters)
    ax.set_title("Clusters (PCA)")
    st.pyplot(fig)