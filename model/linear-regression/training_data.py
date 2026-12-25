from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

X, y = fetch_california_housing(return_X_y=True)
housing = fetch_california_housing()


feature_names = housing.feature_names
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
