import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="AI-Based NIDS", layout="wide")

# Title
st.title("AI-Based Network Intrusion Detection System")

st.write("""
This project uses Machine Learning (Random Forest Algorithm)
to detect malicious network traffic.
""")

# ---------------- DATA GENERATION ----------------
np.random.seed(42)

data = {
    "Flow_Duration": np.random.randint(1, 100000, 2000),
    "Total_Packets": np.random.randint(1, 500, 2000),
    "Packet_Length": np.random.randint(50, 1500, 2000),
    "Label": np.random.choice([0, 1], 2000, p=[0.7, 0.3])
}

df = pd.DataFrame(data)

# ---------------- TRAIN TEST SPLIT ----------------
X = df.drop("Label", axis=1)
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL TRAINING ----------------
model = RandomForestClassifier()
model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ---------------- RESULTS ----------------
st.subheader("Model Accuracy")
st.success(f"Accuracy: {accuracy * 100:.2f}%")

st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax)
st.pyplot(fig)

# ---------------- CODE DISPLAY (FOR SCREENSHOT) ----------------
st.subheader("Project Source Code")

with open("nids_main.py", "r") as file:
    st.code(file.read(), language="python")

