import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import joblib

def main():
    X = np.load('features.npy')
    y = np.load('labels.npy')

    # Stratify ensures the train/test split has equal class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Main improvement: add 'class_weight': ['balanced', None] to GridSearchCV
    params = {'C': [1, 10], 'kernel': ['linear', 'rbf'], 'class_weight': ['balanced', None]}
    grid = GridSearchCV(SVC(probability=True), params, cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)

    print("Best Parameters:", grid.best_params_)
    y_pred = grid.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(grid.best_estimator_, 'svm_model.pkl')

if __name__ == "__main__":
    main()
