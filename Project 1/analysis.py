# Wisconsin Breast Cancer Classification — Reproducible Analysis
# The dataset contains real diagnostic measurements, not synthetic examples.
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv('wisconsin_breast_cancer.csv')
print('Shape:', df.shape)
print('Class counts (0=malignant, 1=benign):', df.diagnosis.value_counts())
print('Missing values:', df.isna().sum().sum())
print('Strongly correlated pairs:', sum(abs(df.drop(columns='diagnosis').corr()).where(lambda a: a>0.9).stack().index.get_level_values(0) != abs(df.drop(columns='diagnosis').corr()).where(lambda a: a>0.9).stack().index.get_level_values(1))//2)
# All predictors are numeric, so no categorical encoding is required.
# No observations are removed as outliers: extreme measurements can be clinically meaningful.
X = df.drop(columns='diagnosis')
y = df['diagnosis']
# Explore natural groups without passing the target to K-means.
cluster_X = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X))
clusters = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(cluster_X)
print('Silhouette score:', silhouette_score(cluster_X, clusters))
# Stratification preserves the class proportions in both sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
# Imputation and scaling are fit on training data only, avoiding test-set leakage.
model = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler()), ('classifier', LogisticRegression(max_iter=3000))])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test, predictions))
print('Confusion matrix:', confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions, target_names=['malignant','benign']))
