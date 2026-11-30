#!/usr/bin/env python3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
import time
import argparse

regressors = {
    "RandomForestRegressor": {"regressor":RandomForestRegressor(),
                              "parameters":{
                                  'n_estimators': [50, 100, 200],
                                  'max_depth': [10, 20, 30, None],
                                  'min_samples_split': [2, 5, 10],
                                  'min_samples_leaf': [1, 2, 4],
                                  'max_features': ['auto', 'sqrt', 'log2']
                                },
                            },
    "SVR": {"regressor":SVR(),
            "parameters":{
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto'],
                'kernel': ['linear', 'rbf', 'poly']
            },
        },
    "KRR": {"regressor":KernelRidge(),
            "parameters":{
                'kernel':['laplacian'], 
                'alpha':np.logspace(-10, -1, 10), 
                'gamma':np.logspace(-10, -1, 10)
            },
        },
}


def run_all_regressions(X,y):
    results = {}
    for regressor_name in regressors.keys():
        start = time.time()
        print("Running regression for " + regressor_name)
        regressor = regressors[regressor_name]["regressor"]
        parameters = regressors[regressor_name]["parameters"]
        cv = GridSearchCV(regressor, parameters, cv=5)
        cv.fit(X, y)
        print("Best parameters: ")
        print(cv.best_params_)
        y_pred = cv.predict(X)
        results[regressor_name] = {
            "best_params": cv.best_params_,
            "MAE": mean_absolute_error(y, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y, y_pred)),
            "R2": r2_score(y, y_pred)
        }
        end = time.time()
        print("Time: " + str(end-start))
    df = pd.DataFrame.from_dict(results, orient='index')
    df.to_csv("results.csv")

def parse_args():
    parser = argparse.ArgumentParser(description="Run regressions on a given matrix.")
    parser.add_argument("--matrix", type=str, required=True, help="Path to the matrix CSV file.")
    parser.add_argument("--y", type=str, required=True, help="Path to the target variable CSV file.")
    return parser.parse_args()    

if __name__ == "__main__":
    args = parse_args()
    matrix_path = args.matrix
    y_path = args.y

    df = pd.read_csv(matrix_path, index_col=0)
    y = pd.read_csv(y_path, index_col=None)
    y = y.values.reshape(len(y),)

    run_all_regressions(df, y)

