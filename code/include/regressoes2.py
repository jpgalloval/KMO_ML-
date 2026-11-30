#!/usr/bin/env python3
import pandas as pd
import numpy as np
# from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
# from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
# from sklearn.svm import SVR
# from sklearn.kernel_ridge import KernelRidge
import time
import argparse
import json
import importlib

def dynamic_import(class_path):
    """
    Importa uma classe dinamicamente a partir de um caminho no formato 'modulo.submodulo.Classe'
    
    Args:
        class_path (str): Caminho completo para a classe (ex: 'sklearn.ensemble.RandomForestRegressor')
    
    Returns:
        A classe importada
    """
    try:
        # Dividir o caminho em módulo e nome da classe
        module_name, class_name = class_path.rsplit('.', 1)
        
        # Importar o módulo dinamicamente
        module = importlib.import_module(module_name)
        
        # Obter a classe do módulo
        cls = getattr(module, class_name)
        
        return cls
    except (ImportError, AttributeError) as e:
        raise ImportError(f"Não foi possível importar {class_path}: {e}")

def load_regressors_from_json(json_path):
    """
    Carrega a configuração dos regressores de um arquivo JSON com suporte a funções especiais
    """
    with open(json_path, 'r') as f:
        config = json.load(f)
    
    regressors = {}
    
    for name, regressor_config in config.items():
        # Obter o caminho completo da classe
        class_path = regressor_config["class_path"]
        
        # Importar dinamicamente a classe
        RegressorClass = dynamic_import(class_path)
        
        # Criar instância do regressor
        regressor = RegressorClass()

        scale = regressor_config.get("scale", 1)
        
        # Processar parâmetros com suporte a funções especiais
        parameters = {}
        for param_name, param_value in regressor_config["parameters"].items():
            parameters[param_name] = parse_parameter_value(param_value)
        
        regressors[name] = {
            "regressor": regressor,
            "parameters": parameters,
            "class_path": class_path,
            "scale": scale
        }
    
    return regressors

def parse_parameter_value(value):
    """
    Processa um valor de parâmetro, suportando diferentes formatos
    """
    # Se for um objeto especial
    if isinstance(value, dict) and "__type__" in value:
        param_type = value["__type__"]
        
        if param_type == "np_logspace":
            start = value.get("start", 0)
            stop = value.get("stop", 1)
            num = value.get("num", 10)
            return np.logspace(start, stop, num=num)
        
        elif param_type == "np_linspace":
            start = value.get("start", 0)
            stop = value.get("stop", 1)
            num = value.get("num", 50)
            return np.linspace(start, stop, num=num)
        
        elif param_type == "np_arange":
            start = value.get("start", 0)
            stop = value.get("stop", 10)
            step = value.get("step", 1)
            return np.arange(start, stop, step)
        
        else:
            raise ValueError(f"Tipo de parâmetro não suportado: {param_type}")
    
    # Se for uma lista
    elif isinstance(value, list):
        # Converter null para None
        value = [None if v is None else v for v in value]
        
        # Verificar se todos os valores são numéricos
        # all_numeric = all(
        #     v is None or isinstance(v, (int, float, np.integer, np.floating)) 
        #     for v in value
        # )
        
        # if all_numeric and any(v is not None for v in value):
        #     # Converter para array numpy
        #     return np.array([np.nan if v is None else float(v) for v in value])
        
        return value
    
    # Valor único
    else:
        return value
    
def run_all_regressions(X,y,regressors, output_path="results.csv"):
    results = {}
    for regressor_name, regressor_info in regressors.items():
        start = time.time()
        print(f"\n{'='*60}")
        print(f"Executando {regressor_name}")
        print(f"Classe: {regressor_info['class_path']}")
        print(f"{'='*60}")
        
        regressor = regressor_info["regressor"]
        parameters = regressor_info["parameters"]
        scale = regressor_info["scale"]
        if scale == 0:
            cv = GridSearchCV(regressor, parameters, cv=5)
        else:
            reg_pipe = Pipeline([
                ("scaler", StandardScaler()),
                (regressor_name, regressor)
            ])
            cv = GridSearchCV(reg_pipe, parameters, cv=5)
        cv.fit(X, y)
        print("Best parameters: ")
        print(cv.best_params_)
        y_pred = cv.predict(X)
        results[regressor_name] = {
            "scale": scale,
            "best_params": cv.best_params_,
            "MAE": mean_absolute_error(y, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y, y_pred)),
            "R2": r2_score(y, y_pred)
        }
        end = time.time()
        print("Time: " + str(end-start))
    with open('results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    df = pd.DataFrame.from_dict(results, orient='index')
    df.to_csv(output_path)

def parse_args():
    parser = argparse.ArgumentParser(description="Run regressions on a given matrix.")
    parser.add_argument("--matrix", type=str, required=True, help="Path to the matrix CSV file.")
    parser.add_argument("--y", type=str, required=True, help="Path to the target variable CSV file.")
    parser.add_argument("--regressors", type=str, required=True, help="Path to the regressors JSON file.")
    # output dir
    parser.add_argument("--output", type=str, required=False, help="Path to the output CSV file.", default="results.csv")
    return parser.parse_args()    

if __name__ == "__main__":
    args = parse_args()
    matrix_path = args.matrix
    y_path = args.y
    regressors_path = args.regressors
    output_path = args.output

    df = pd.read_csv(matrix_path, index_col=0)
    y = pd.read_csv(y_path, index_col=None)
    y = y.values.reshape(len(y),)
    regressors = load_regressors_from_json(regressors_path)

    run_all_regressions(df, y, regressors, output_path)

