from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

# Define hyperparameter grid
param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l2'],  # 'l1' requires solver='liblinear' and sparse matrix handling
    'solver': ['liblinear'],
    'max_iter': [100, 200, 500, 1000]
}

# Grid Search with 5-fold cross-validation
grid_search = GridSearchCV(LogisticRegression(multi_class='ovr'), param_grid, cv=5, scoring='f1_weighted', verbose=1)
grid_search.fit(X_train, y_train)

# Evaluate best model
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("Best Parameters:", grid_search.best_params_)
print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
