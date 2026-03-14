import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Load the Evaluation Data
eval_data = pd.read_csv('/home/zainab/my_project/ML/Master_Evaluation_Data.csv')

# 2. Load the trained "Brain"
model_filename = '/home/zainab/my_project/ML/jamming_decision_tree_model.pkl'
clf = joblib.load(model_filename)

# 3. Prepare features (X) and true labels (y)
X_eval = eval_data.drop(columns=['Label', 'Trace'])
y_true = eval_data['Label']

# 4. Predict
y_pred = clf.predict(X_eval)

# 5. Accuracy
acc = accuracy_score(y_true, y_pred)
print(f"Overall Accuracy: {acc * 100:.2f}%")

# --- 6. PLOT CONFUSION MATRIX ---
labels = ['Clear', 'Single-Tone', 'Gaussian', 'Sweep']
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Jamming Detection Confusion Matrix')
plt.savefig('/home/zainab/my_project/ML/confusion_matrix.png')
plt.close() # Close to start a fresh image

# --- 7. PLOT CLASSIFICATION REPORT AS IMAGE ---
# We use output_dict=True to turn the report into numbers we can plot
report_dict = classification_report(y_true, y_pred, target_names=labels, output_dict=True)

# Convert to DataFrame and remove 'accuracy' (it's a single number, looks weird in a heatmap)
report_df = pd.DataFrame(report_dict).iloc[:-1, :].T 

plt.figure(figsize=(10, 5))
sns.heatmap(report_df, annot=True, cmap='RdYlGn', fmt='.2f')
plt.title('Classification Report (Precision, Recall, F1)')
plt.savefig('/home/zainab/my_project/ML/classification_report.png')
plt.close()

print("Both images (confusion_matrix.png and classification_report.png) have been saved!")