import ConfigSpace

import sklearn.compose
import sklearn.impute
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import pandas as pd
from scipy.stats import spearmanr


class SurrogateModel:

    def __init__(self, config_space):
        self.config_space = config_space
        self.df = None
        self.model = None
        self.preprocessor = None

    def fit(self, df, verbose=False):
        """
        Receives a data frame, in which each column (except for the last two) represents a hyperparameter, the
        penultimate column represents the anchor size, and the final column represents the performance.

        :param df: the dataframe with performances
        :return: Does not return anything, but stores the trained model in self.model
        """
        self.df = df

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        self.cat_cols = X.select_dtypes(exclude=['number']).columns
        self.num_cols = X.select_dtypes(include=['number']).columns

        self.preprocessor = sklearn.compose.ColumnTransformer(
            transformers=[
                ('num', sklearn.impute.SimpleImputer(strategy='median'), self.num_cols),
                ('cat', Pipeline([
                    ('imputer', sklearn.impute.SimpleImputer(strategy='most_frequent')),
                    ('onehot', sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore', drop='first'))
                ]), self.cat_cols)
            ], verbose_feature_names_out=False
        )

        X = self.preprocessor.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = RandomForestRegressor(random_state=42).fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        if verbose:
            print(f'MSE: {mean_squared_error(y_test, y_pred)}')
            print(f'R2: {r2_score(y_test, y_pred)}')
            spearman = spearmanr(y_test, y_pred)
            print(f'Spearman: {spearman.correlation} (p-value: {spearman.pvalue})')


    def predict(self, theta_new):
        """
        Predicts the performance of a given configuration theta_new

        :param theta_new: a dict, where each key represents the hyperparameter (or anchor)
        :return: float, the predicted performance of theta new (which can be considered the ground truth)
        """
        theta_df = pd.DataFrame([theta_new])
        theta_df = theta_df.reindex(columns=self.cat_cols.union(self.num_cols), fill_value=None)
        theta_arr = self.preprocessor.transform(theta_df)
        return self.model.predict(theta_arr)[0]
