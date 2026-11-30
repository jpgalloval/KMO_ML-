import json
import numpy as np
import pandas as pd
import importlib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time

def kennard_stone_split(X, y, test_size=0.3, random_state=None):
    """
    Implementação do algoritmo Kennard-Stone para divisão de dados.
    
    Parâmetros:
    X: array-like, shape (n_samples, n_features)
        Dados de entrada
    y: array-like, shape (n_samples,)
        Dados de saída
    test_size: float
        Proporção de dados para teste (padrão: 0.3)
    random_state: int
        Semente para reprodutibilidade
        
    Retorna:
    X_train, X_test, y_train, y_test
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)
    n_train = n_samples - n_test
    
    # Calcula a matriz de distâncias euclidianas
    distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            dist = np.sqrt(np.sum((X[i] - X[j]) ** 2))
            distances[i, j] = dist
            distances[j, i] = dist
    
    # Passo 1: Encontra o par de amostras mais distantes
    max_dist = 0
    idx1, idx2 = 0, 0
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if distances[i, j] > max_dist:
                max_dist = distances[i, j]
                idx1, idx2 = i, j
    
    # Inicializa conjuntos de treino e teste
    train_indices = [idx1, idx2]
    remaining_indices = list(set(range(n_samples)) - set(train_indices))
    
    # Passo 2: Adiciona amostras iterativamente ao conjunto de treino
    while len(train_indices) < n_train:
        max_min_dist = -1
        selected_idx = -1
        
        for i in remaining_indices:
            # Encontra a distância mínima para qualquer amostra no conjunto de treino
            min_dist = min([distances[i, j] for j in train_indices])
            
            if min_dist > max_min_dist:
                max_min_dist = min_dist
                selected_idx = i
        
        # Adiciona a amostra selecionada ao conjunto de treino
        train_indices.append(selected_idx)
        remaining_indices.remove(selected_idx)
    
    # Conjunto de teste são as amostras restantes
    test_indices = remaining_indices
    
    # Converte para arrays numpy
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test

def import_model_mapping(mapping_file='model_mapping.json'):
    """
    Carrega o mapeamento de modelos de um arquivo JSON.
    
    Parâmetros:
    mapping_file: str
        Caminho para o arquivo JSON com mapeamento de modelos
        
    Retorna:
    dict com mapeamento de modelos
    """
    try:
        with open(mapping_file, 'r') as f:
            mapping = json.load(f)
        print(f"Mapeamento de modelos carregado de {mapping_file}")
        return mapping
    except FileNotFoundError:
        print(f"Arquivo {mapping_file} não encontrado. Usando mapeamento padrão.")
    except json.JSONDecodeError as e:
        print(f"Erro ao decodificar JSON do arquivo {mapping_file}: {e}")
        return {}

def import_sklearn_model(model_name, model_mapping):
    """
    Importa dinamicamente um modelo usando o mapeamento fornecido.
    
    Parâmetros:
    model_name: str
        Nome do modelo (ex: 'RandomForestRegressor', 'SVR', etc.)
    model_mapping: dict
        Dicionário com mapeamento de modelos para módulos
        
    Retorna:
    Classe do modelo
    """
    # Verifica se o modelo está no mapeamento
    if model_name in model_mapping:
        module_path = model_mapping[model_name]
        try:
            # Importa o módulo dinamicamente
            module = importlib.import_module(module_path)
            # Obtém a classe do modelo
            model_class = getattr(module, model_name)
            print(f"Modelo {model_name} importado de {module_path}")
            return model_class
        except (ImportError, AttributeError) as e:
            print(f"Erro ao importar {model_name} de {module_path}: {e}")
            # Tenta métodos alternativos se o mapeamento direto falhar
    else:
        print(f"Modelo {model_name} não encontrado no mapeamento. Tentando importar automaticamente...")
    
    # Se não encontrou no mapeamento, tenta importar de módulos comuns
    common_modules = [
        'sklearn.ensemble',
        'sklearn.svm',
        'sklearn.linear_model',
        'sklearn.neighbors',
        'sklearn.tree',
        'sklearn.neural_network',
        'sklearn.gaussian_process',
        'sklearn.kernel_ridge',
        'xgboost',
        'lightgbm',
        'catboost'
    ]
    
    for module_path in common_modules:
        try:
            module = importlib.import_module(module_path)
            if hasattr(module, model_name):
                model_class = getattr(module, model_name)
                print(f"Modelo {model_name} encontrado em {module_path}")
                return model_class
        except ImportError:
            continue
    
    # Se não encontrou em lugar nenhum, levanta exceção
    raise ImportError(f"Não foi possível importar o modelo {model_name}")

def clean_parameters(model_name, params):
    """
    Limpa os parâmetros removendo prefixos como 'SVR__', 'KernelRidge__', etc.
    
    Parâmetros:
    model_name: str
        Nome do modelo
    params: dict
        Dicionário de parâmetros
        
    Retorna:
    dict com parâmetros limpos
    """
    cleaned_params = {}
    
    for key, value in params.items():
        # Remove prefixo (ex: 'SVR__', 'KernelRidge__')
        if '__' in key:
            # Mantém apenas a parte após o último '__'
            cleaned_key = key.split('__')[-1]
        else:
            cleaned_key = key
        
        # Converte valores de string para tipos apropriados quando necessário
        if isinstance(value, str):
            if value.lower() == 'none':
                value = None
            elif value.lower() == 'true':
                value = True
            elif value.lower() == 'false':
                value = False
            elif value.isdigit():
                value = int(value)
            else:
                try:
                    value = float(value)
                except ValueError:
                    pass
        
        cleaned_params[cleaned_key] = value
    
    return cleaned_params

def load_data_from_csv(X_file='X.csv', y_file='y.csv'):
    """
    Carrega dados X e y de arquivos CSV.
    
    Parâmetros:
    X_file: str
        Caminho para o arquivo CSV com features
    y_file: str
        Caminho para o arquivo CSV com target
        
    Retorna:
    X, y como arrays numpy
    """
    try:
        # Carrega X
        X_df = pd.read_csv(X_file,index_col=0)
        X = X_df.values
        print(f"Dados X carregados de {X_file}: {X.shape}")
        
        # Carrega y
        y_df = pd.read_csv(y_file)
        # Se y tiver múltiplas colunas, usa apenas a primeira
        if y_df.shape[1] > 1:
            print(f"Aviso: {y_file} tem {y_df.shape[1]} colunas. Usando apenas a primeira coluna como target.")
            y = y_df.iloc[:, 0].values
        else:
            y = y_df.values.flatten()
        
        print(f"Dados y carregados de {y_file}: {y.shape}")
        
        # Verifica se as dimensões são compatíveis
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"Número de amostras incompatível: X tem {X.shape[0]}, y tem {y.shape[0]}")
        
        return X, y
    except FileNotFoundError as e:
        print(f"Erro ao carregar arquivo: {e}")
        raise
    except Exception as e:
        print(f"Erro ao processar dados: {e}")
        raise

def save_metrics_to_csv(metrics_list, output_file='validation_metrics.csv'):
    """
    Salva as métricas em um arquivo CSV.
    
    Parâmetros:
    metrics_list: list
        Lista de dicionários com métricas de cada modelo
    output_file: str
        Caminho para o arquivo CSV de saída
    """
    if not metrics_list:
        print("Nenhuma métrica para salvar.")
        return
    
    # Cria DataFrame
    df = pd.DataFrame(metrics_list)
    
    # Ordena por R² de validação (do maior para o menor)
    if 'R2_external' in df.columns:
        df = df.sort_values(by='R2_external', ascending=False)
    
    # Salva para CSV
    df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\nMétricas salvas em: {output_file}")
    print(f"Total de modelos avaliados: {len(metrics_list)}")
    
    return df

def create_summary_statistics(metrics_list):
    """
    Cria estatísticas resumidas das métricas.
    
    Parâmetros:
    metrics_list: list
        Lista de dicionários com métricas de cada modelo
        
    Retorna:
    dict com estatísticas resumidas
    """
    if not metrics_list:
        return {}
    
    df = pd.DataFrame(metrics_list)
    
    summary = {
        'total_models': len(metrics_list),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'best_model': None,
        'best_r2': 0
    }
    
    # Encontra o melhor modelo por R² de validação
    if 'R2_external' in df.columns and not df.empty:
        best_idx = df['R2_external'].idxmax()
        summary['best_model'] = df.loc[best_idx, 'model_name']
        summary['best_r2'] = df.loc[best_idx, 'R2_external']
    
    return summary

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
