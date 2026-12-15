# DAY 6 - ALL 12 MACHINE LEARNING PROGRAMS

import pandas as pd

# --------------------------------------------------
# 1. SUPERVISED LEARNING
# --------------------------------------------------
print("\n1. SUPERVISED LEARNING")

from sklearn.tree import DecisionTreeClassifier

X = [
    [8, 4500, 0],
    [1, 500, 2],
    [5, 2800, 0],
    [2, 900, 1],
    [7, 4000, 0],
    [1, 700, 3],
    [6, 3500, 0],
    [2, 800, 2]
]

y = ["No", "Yes", "No", "Yes",
     "No", "Yes", "No", "Yes"]

model = DecisionTreeClassifier()
model.fit(X, y)

new_customer = [[1, 600, 2]]
prediction = model.predict(new_customer)

print("Customer Churn Prediction:", prediction[0])


# --------------------------------------------------
# 2. UNSUPERVISED LEARNING
# --------------------------------------------------
print("\n2. UNSUPERVISED LEARNING")

from sklearn.cluster import KMeans

data = {
    "Visits": [10, 9, 8, 5, 4, 6, 2, 1, 2],
    "Spending": [5000, 4500, 4200, 2500, 2000,
                 2800, 800, 500, 900]
}

df = pd.DataFrame(data)

model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(df)

df["Group"] = model.labels_

print(df)


# --------------------------------------------------
# 3. FEATURE AND TARGET
# --------------------------------------------------
print("\n3. FEATURE AND TARGET")

data = {
    "Customer": ["C101", "C102", "C103", "C104", "C105"],
    "Visits": [8, 1, 5, 2, 7],
    "Spending": [4500, 500, 2800, 900, 4000],
    "Complaints": [0, 2, 0, 1, 0],
    "Churned": ["No", "Yes", "No", "Yes", "No"]
}

df = pd.DataFrame(data)
print(df)

X = df[["Visits", "Spending", "Complaints"]]
y = df["Churned"]

print("Features:")
print(X)

print("Target:")
print(y)


# --------------------------------------------------
# 4. TRAIN AND TEST SPLIT
# --------------------------------------------------
print("\n4. TRAIN AND TEST SPLIT")

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 5. LABEL ENCODING
# --------------------------------------------------
print("\n5. LABEL ENCODING")

from sklearn.preprocessing import LabelEncoder

membership = ["Bronze", "Silver", "Gold", "Bronze", "Gold"]

encoder = LabelEncoder()
encoded = encoder.fit_transform(membership)

print(encoded)


# --------------------------------------------------
# 6. ONE HOT ENCODING
# --------------------------------------------------
print("\n6. ONE HOT ENCODING")

data = {
    "City": ["Chennai", "Trichy", "Madurai", "Chennai"]
}

df_city = pd.DataFrame(data)

encoded = pd.get_dummies(
    df_city,
    columns=["City"],
    dtype=int
)

print(encoded)


# --------------------------------------------------
# 7. MIN MAX SCALER
# --------------------------------------------------
print("\n7. MIN MAX SCALER")

from sklearn.preprocessing import MinMaxScaler

data = [
    [8, 4500],
    [1, 500],
    [5, 2800]
]

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

print(scaled_data)


# --------------------------------------------------
# 8. STANDARD SCALER
# --------------------------------------------------
print("\n8. STANDARD SCALER")

from sklearn.preprocessing import StandardScaler

spending = [[1000], [2000], [3000], [4000], [5000]]

scaler = StandardScaler()
result = scaler.fit_transform(spending)

print(result)


# --------------------------------------------------
# 9. OUTLIERS
# --------------------------------------------------
print("\n9. OUTLIERS")

spending = [450, 600, 700, 800, 75000]

df_outlier = pd.DataFrame({
    "Spending": spending
})

Q1 = df_outlier["Spending"].quantile(0.25)
Q3 = df_outlier["Spending"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df_outlier[
    (df_outlier["Spending"] < lower) |
    (df_outlier["Spending"] > upper)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower limit:", lower)
print("Upper limit:", upper)
print("Outliers:")
print(outliers)


# --------------------------------------------------
# 10. FEATURE ENGINEERING
# --------------------------------------------------
print("\n10. FEATURE ENGINEERING")

data = {
    "Customer": ["C101", "C102", "C103"],
    "Total_Spending": [12000, 6000, 15000],
    "Orders": [4, 3, 5]
}

df_feature = pd.DataFrame(data)

df_feature["Average_Order_Value"] = (
    df_feature["Total_Spending"] / df_feature["Orders"]
)

print(df_feature)


# --------------------------------------------------
# 11. FEATURE SELECTION
# --------------------------------------------------
print("\n11. FEATURE SELECTION")

data = {
    "Customer_ID": [101, 102, 103, 104],
    "Visits": [8, 1, 5, 2],
    "Spending": [4500, 500, 2800, 900],
    "Complaints": [0, 2, 0, 1],
    "Favourite_Colour": ["Red", "Blue", "Green", "Red"],
    "Churned": ["No", "Yes", "No", "Yes"]
}

df_selection = pd.DataFrame(data)

X = df_selection[
    ["Visits", "Spending", "Complaints"]
]

y = df_selection["Churned"]

print("Selected Features:")
print(X)

print("\nTarget:")
print(y)


# --------------------------------------------------
# 12. DATA LEAKAGE
# --------------------------------------------------
print("\n12. DATA LEAKAGE")

data = {
    "Visits": [8, 1, 5, 2],
    "Spending": [4500, 500, 2800, 900],
    "Account_Closed": [0, 1, 0, 1],
    "Churned": ["No", "Yes", "No", "Yes"]
}

df_leakage = pd.DataFrame(data)

# Wrong: using information that reveals the answer
X_wrong = df_leakage[
    ["Visits", "Spending", "Account_Closed"]
]

# Correct: use information available before churn
X_correct = df_leakage[
    ["Visits", "Spending"]
]

y = df_leakage["Churned"]

print("Wrong features:")
print(X_wrong)

print("\nCorrect features:")
print(X_correct)


# --------------------------------------------------
# END OF ALL 12 PROGRAMS
# --------------------------------------------------
print("\nALL 12 PROGRAMS COMPLETED SUCCESSFULLY!")
