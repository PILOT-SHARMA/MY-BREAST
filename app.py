import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


@st.cache_data
def load_data():
    df = pd.read_csv("breast-cancer.csv")
    return df


df = load_data()
st.title("🔬 Incremental SVM Breast Cancer Classifier")

st.write("### Dataset Preview")
st.dataframe(df.head())


X = df.drop("diagnosis", axis=1).values
y = df["diagnosis"].values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


clf = SGDClassifier(
    loss="hinge",  # SVM loss
    learning_rate="optimal",
    max_iter=5,
    tol=None,
    random_state=42
)


batch_size = 50
num_batches = int(len(X_train) / batch_size)

for i in range(num_batches):
    start = i * batch_size
    end = start + batch_size
    clf.partial_fit(X_train[start:end], y_train[start:end], classes=np.unique(y))


y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.write(f"### 📊 Model Accuracy: **{acc:.4f}**")


st.write("## 🔍 Try a Prediction")

input_data = []
columns = df.drop("diagnosis", axis=1).columns

for col in columns:
    val = st.number_input(col, value=float(df[col].mean()))
    input_data.append(val)

if st.button("Predict"):
    sample = np.array(input_data).reshape(1, -1)
    sample = scaler.transform(sample)
    pred = clf.predict(sample)

    st.success(f"### 🎯 Prediction: {'Malignant (1)' if pred[0]==1 else 'Benign (0)'}")
