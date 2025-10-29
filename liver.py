import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load and clean data
df = pd.read_csv('/Users/dinesh/Downloads/liver.csv')
df = df.drop_duplicates()
df['AG'] = df['AG'].fillna(0)

# Encode categorical columns
df_encoded = df.copy()
for column in df_encoded.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df_encoded[column] = le.fit_transform(df_encoded[column])

# Scale numerical columns
scaler = MinMaxScaler()
scaled_values = pd.DataFrame(scaler.fit_transform(df_encoded), columns=df_encoded.columns)
df_encoded = scaled_values

# Split data
X = df_encoded.drop(columns=["TB"])
y = df_encoded['TB']
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R² Score:", r2)

# Visualization
plt.scatter(y_test, y_pred, color='orange', marker='*')
plt.plot([0, 1], [0, 1], color='blue', linestyle='--')
plt.xlabel("Actual Output")
plt.ylabel("Predicted Output")
plt.title("Actual vs Predicted Output")
plt.grid(True)
plt.legend(['Ideal', 'Data'])
plt.show()
