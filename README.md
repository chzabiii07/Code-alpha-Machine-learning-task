# Code-alpha-Machine-learning-task
CodeAlpha Machine Learning Internship Tasks
# ==========================================
# TASK 1: CREDIT SCORING MODEL
# ==========================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

np.random.seed(42)
data_size = 1000
data = {
    'Income': np.random.randint(20000, 150000, size=data_size),
    'Debt': np.random.randint(1000, 50000, size=data_size),
    'Payment_History_Score': np.random.randint(300, 850, size=data_size),
    'Age': np.random.randint(21, 70, size=data_size),
    'Default': np.random.choice([0, 1], size=data_size, p=[0.8, 0.2])
}
df = pd.DataFrame(data)
X = df[['Income', 'Debt', 'Payment_History_Score', 'Age']]
y = df['Default']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print("Task 1 Results:")
print(classification_report(y_test, y_pred))


# ==========================================
# TASK 2: HANDWRITTEN CHARACTER RECOGNITION
# ==========================================
import tensorflow as tf
from tensorflow.keras import layers, models

mnist = tf.keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0

model_cnn = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

model_cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_cnn.fit(X_train, y_train, epochs=1, batch_size=128)
test_loss, test_acc = model_cnn.evaluate(X_test, y_test, verbose=0)
print(f"\nTask 2 Test Accuracy: {test_acc*100:.2f}%")


# ==========================================
# TASK 3: DISEASE PREDICTION FROM MEDICAL DATA
# ==========================================
from sklearn.datasets import load_breast_cancer

cancer_data = load_breast_cancer()
X_m = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
y_m = cancer_data.target

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_m, y_m, test_size=0.2, random_state=42)
scaler_m = StandardScaler()
X_train_scaled_m = scaler_m.fit_transform(X_train_m)
X_test_scaled_m = scaler_m.transform(X_test_m)

model_m = RandomForestClassifier(n_estimators=100, random_state=42)
model_m.fit(X_train_scaled_m, y_train_m)
y_pred_m = model_m.predict(X_test_scaled_m)
print("\nTask 3 Results:")
print(classification_report(y_test_m, y_pred_m, target_names=cancer_data.target_names))
