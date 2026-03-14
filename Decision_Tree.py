import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib  # Used to save the model for later use

# 1. Load your master dataset
# Make sure this filename matches the one we created earlier
file_path = '/home/zainab/my_project/ML/Master_Training_Data.csv'
data = pd.read_csv(file_path)

# 2. Prepare X (Features) and y (Labels)
# We tell Python to drop 'Label' because it's the answer, 
# and 'Trace' because it's a name, not a number.
X = data.drop(columns=['Label', 'Trace'])
y = data['Label']

print(f"Training on {len(data)} traces with features: {list(X.columns)}")

# 3. Initialize the Decision Tree
# 'random_state=42' ensures the results are the same every time you run it
clf = DecisionTreeClassifier(random_state=42)

# 4. Train the model on 100% of the data
# This is where the "learning" happens
clf.fit(X, y)

print("Training complete!")

# 5. Save the trained model to a file
# This is like "exporting" the brain of your sensor so you can use it later
model_filename = '/home/zainab/my_project/ML/jamming_decision_tree_model.pkl'
joblib.dump(clf, model_filename)

print(f"Model saved as: {model_filename}")

# Optional: Print how important each feature was
for feature, importance in zip(X.columns, clf.feature_importances_):
    print(f"Feature: {feature:25} Importance: {importance:.4f}")