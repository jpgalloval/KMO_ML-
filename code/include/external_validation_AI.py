#!/usr/bin/env python3

import json
import numpy as np
import pandas as pd
import importlib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import argparse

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

def run(X_file, y_file, results_file, mapping_file, test_size=0.3):
    random_state = 42
    output_csv = 'validation_metrics.csv'
    summary_file = 'validation_summary.txt'
    
    print("Validação Externa usando Kennard-Stone")
    print("=" * 70)
    
    # Lista para armazenar todas as métricas
    all_metrics = []
    
    try:
        # 1. Carrega o mapeamento de modelos
        model_mapping = import_model_mapping(mapping_file)
        
        # 2. Carrega os resultados dos modelos
        with open(results_file, 'r') as f:
            results = json.load(f)
        print(f"Resultados carregados de {results_file}")
        
        # 3. Carrega os dados X e y
        X, y = load_data_from_csv(X_file, y_file)
        
        # Para cada modelo no JSON
        for model_name, model_info in results.items():
            print(f"\n{'='*60}")
            print(f"Modelo: {model_name}")
            print(f"{'='*60}")

            model_metrics = {
                'model_name': model_name,
                'scale_used': model_info['scale'],
                'parameters': str(model_info['best_params']),
                'train_size': 0,
                'test_size': 0
            }
            
            try:
                # Importa o modelo dinamicamente
                model_class = import_sklearn_model(model_name, model_mapping)
                
                # Limpa os parâmetros (remove prefixos)
                cleaned_params = clean_parameters(model_name, model_info['best_params'])
                
                # Divisão dos dados usando Kennard-Stone
                X_train, X_test, y_train, y_test = kennard_stone_split(
                    X, y, test_size=test_size, random_state=random_state
                )
                
                # Aplica escala se necessário
                if model_info['scale'] == 1:
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                else:
                    X_train_scaled = X_train
                    X_test_scaled = X_test
                
                # Cria e treina o modelo com os melhores parâmetros
                model = model_class(**cleaned_params)
                
                # Adiciona random_state se o modelo suportar
                # if hasattr(model, 'random_state') or 'random_state' in model.get_params().keys():
                #     model.set_params(random_state=random_state)
                
                # Treina o modelo
                model.fit(X_train_scaled, y_train)
                
                # Faz previsões
                y_pred = model.predict(X_test_scaled)
                
                # Calcula métricas
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                # Exibe resultados
                print(f"Tamanho do treino: {len(X_train)}")
                print(f"Tamanho do teste: {len(X_test)}")
                print(f"Parâmetros usados: {cleaned_params}")
                print(f"MAE (validação externa): {mae:.6f}")
                print(f"RMSE (validação externa): {rmse:.6f}")
                print(f"R² (validação externa): {r2:.6f}")
                
                # Compara com os resultados originais do JSON
                print(f"MAE (original): {model_info['MAE']:.6f}")
                print(f"RMSE (original): {model_info['RMSE']:.6f}")
                print(f"R² (original): {model_info['R2']:.6f}")

                # Calcula métricas de validação externa
                mae_external = mean_absolute_error(y_test, y_pred)
                rmse_external = np.sqrt(mean_squared_error(y_test, y_pred))
                r2_external = r2_score(y_test, y_pred)

                # Métricas originais do JSON
                mae_original = model_info['MAE']
                rmse_original = model_info['RMSE']
                r2_original = model_info['R2']
                
                 # Calcula diferença percentual
                mae_diff = ((mae_external - mae_original) / mae_original) * 100 if mae_original != 0 else float('inf')
                rmse_diff = ((rmse_external - rmse_original) / rmse_original) * 100 if rmse_original != 0 else float('inf')
                r2_diff = ((r2_external - r2_original) / r2_original) * 100 if r2_original != 0 else float('inf')
                
                print(f"Diferença MAE: {mae_diff:+.2f}%")
                print(f"Diferença RMSE: {rmse_diff:+.2f}%")
                print(f"Diferença R²: {r2_diff:+.2f}%")
                
                # Avaliação qualitativa
                if abs(r2_diff) < 5:
                    print("Avaliação: Bom desempenho (diferença < 5%)")
                elif abs(r2_diff) < 10:
                    print("Avaliação: Desempenho aceitável (diferença < 10%)")
                else:
                    print("Avaliação: Diferença significativa (> 10%)")

                # Adiciona métricas ao dicionário
                model_metrics.update({
                    'MAE_original': mae_original,
                    'RMSE_original': rmse_original,
                    'R2_original': r2_original,
                    'MAE_external': mae_external,
                    'RMSE_external': rmse_external,
                    'R2_external': r2_external,
                    'MAE_diff_percent': mae_diff,
                    'RMSE_diff_percent': rmse_diff,
                    'R2_diff_percent': r2_diff,
                    'status': 'SUCCESS'
                })
                    
            except Exception as e:
                print(f"Erro ao processar modelo {model_name}: {e}")
                import traceback
                traceback.print_exc()
                model_metrics.update({
                    'MAE_original': model_info.get('MAE', None),
                    'RMSE_original': model_info.get('RMSE', None),
                    'R2_original': model_info.get('R2', None),
                    'MAE_external': None,
                    'RMSE_external': None,
                    'R2_external': None,
                    'MAE_diff_percent': None,
                    'RMSE_diff_percent': None,
                    'R2_diff_percent': None,
                    'status': f'ERROR: {str(e)[:100]}',  # Limita o tamanho da mensagem de erro
                    'evaluation': 'Falha na validação'
                })
                print(f"Continuando para o próximo modelo...\n")
                continue

             # Adiciona métricas deste modelo à lista
            all_metrics.append(model_metrics)
                
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado: {e}")
        print("Certifique-se de que os arquivos necessários existem:")
        print(f"  - {results_file}")
        print(f"  - {mapping_file} (opcional)")
        print(f"  - {X_file}")
        print(f"  - {y_file}")
    except Exception as e:
        print(f"Erro inesperado: {e}")
        import traceback
        traceback.print_exc()

    # Salva todas as métricas em CSV
    if all_metrics:
        df = save_metrics_to_csv(all_metrics, output_csv)
        
        # Cria estatísticas resumidas
        summary = create_summary_statistics(all_metrics)
        
        # Salva resumo em arquivo de texto
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("RESUMO DA VALIDAÇÃO EXTERNA (KENNARD-STONE)\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Data/hora da execução: {summary['timestamp']}\n")
            f.write(f"Total de modelos avaliados: {summary['total_models']}\n")
            f.write(f"Melhor modelo: {summary['best_model']}\n")
            f.write(f"Melhor R² (validação externa): {summary['best_r2']:.6f}\n\n")
            
            f.write("DETALHES DOS MODELOS:\n")
            f.write("-" * 50 + "\n")
            
            for i, metrics in enumerate(all_metrics, 1):
                f.write(f"\n{i}. {metrics['model_name']}\n")
                f.write(f"   Status: {metrics['status']}\n")
                if metrics['status'] == 'SUCCESS':
                    f.write(f"   R² (original): {metrics['R2_original']:.6f}\n")
                    f.write(f"   R² (validação): {metrics['R2_external']:.6f}\n")
                    f.write(f"   Diferença R²: {metrics['R2_diff_percent']:+.2f}%\n")
                else:
                    f.write(f"   Avaliação: {metrics['evaluation']}\n")
                f.write(f"   Tamanho treino/teste: {metrics['train_size']}/{metrics['test_size']}\n")
        
        print(f"\nResumo salvo em: {summary_file}")
        
        # Exibe estatísticas básicas no console
        print("\n" + "=" * 70)
        print("ESTATÍSTICAS RESUMIDAS:")
        print("-" * 70)
        
        successful_models = [m for m in all_metrics if m['status'] == 'SUCCESS']
        failed_models = [m for m in all_metrics if m['status'] != 'SUCCESS']
        
        print(f"Modelos processados com sucesso: {len(successful_models)}")
        print(f"Modelos com erro: {len(failed_models)}")
        
        if successful_models:
            # Converte para DataFrame para facilitar cálculos
            success_df = pd.DataFrame(successful_models)
            
            # Encontra o melhor e pior modelo por R² de validação
            best_idx = success_df['R2_external'].idxmax()
            worst_idx = success_df['R2_external'].idxmin()
            
            print(f"\nMelhor modelo (maior R²): {success_df.loc[best_idx, 'model_name']}")
            print(f"  R² (validação): {success_df.loc[best_idx, 'R2_external']:.6f}")
            print(f"  Diferença R²: {success_df.loc[best_idx, 'R2_diff_percent']:+.2f}%")
            
            print(f"\nPior modelo (menor R²): {success_df.loc[worst_idx, 'model_name']}")
            print(f"  R² (validação): {success_df.loc[worst_idx, 'R2_external']:.6f}")
            print(f"  Diferença R²: {success_df.loc[worst_idx, 'R2_diff_percent']:+.2f}%")
            
            # Média das diferenças
            avg_r2_diff = success_df['R2_diff_percent'].mean()
            print(f"\nDiferença média de R²: {avg_r2_diff:+.2f}%")

def parse_args():
    parser = argparse.ArgumentParser(description="Validação Externa usando Kennard-Stone")
    parser.add_argument('-X', '--X_file', type=str, default='X.csv', help='Caminho para o arquivo CSV com features')
    parser.add_argument('-y', '--y_file', type=str, default='y.csv', help='Caminho para o arquivo CSV com target')
    parser.add_argument('-r', '--results_file', type=str, default='results.json', help='Caminho para o arquivo JSON com resultados dos modelos')
    parser.add_argument('-m', '--mapping_file', type=str, default='model_mapping.json', help='Caminho para o arquivo JSON com mapeamento de modelos')
    parser.add_argument('-t', '--test_size', type=float, default=0.3, help='Proporção de dados para teste (padrão: 0.3)')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run(X_file=args.X_file, y_file=args.y_file, results_file=args.results_file, mapping_file=args.mapping_file, test_size=args.test_size)