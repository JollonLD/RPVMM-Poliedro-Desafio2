"""Interface Streamlit para Previsão de Tiragem de Livros
-------------------------------------------------------
Sistema usando XGBoost com tunagem automática de hiperparâmetros
Baseado em nova_base.ipynb

Autor: Sistema de ML para Previsão de Tiragem
Data: 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import warnings
import os
warnings.filterwarnings('ignore')

# ============================================================================
# FUNÇÕES DE BACKEND - BASEADAS EM nova_base.ipynb
# ============================================================================

@st.cache_data
def load_data(file_path):
    """Carrega dados do arquivo TiragemDados.csv"""
    try:
        data = pd.read_csv(file_path)
        st.success(f"Dados carregados: {len(data)} registros")
        return data
    except Exception as e:
        st.error(f"Erro ao carregar dados: {e}")
        st.stop()


def prepare_pivot_data(data, target_year, min_historical_years=2):
    """
    Prepara dados no formato pivot seguindo nova_base.ipynb
    
    NOVA ABORDAGEM: Filtra livros que não têm histórico suficiente nos anos anteriores
    Isso evita treinar com livros que só aparecem no target_year
    
    Args:
        data: DataFrame original
        target_year: Ano alvo
        min_historical_years: Número mínimo de anos com dados > 0 antes do target_year
    
    Returns:
        data_pivot: DataFrame pivotado pronto para treino (apenas livros com histórico)
        data_pivot_completo: DataFrame com TODOS os livros (para previsão)
    """
    # 1. Limpar dados
    data = data.copy()
    columns_to_drop = ['Unnamed: 0', 'SISTEMA DE ENSINO', 'QTD_INICIAL']
    data = data.drop(columns=[col for col in columns_to_drop if col in data.columns], errors='ignore')
    
    # 2. Criar pivot table
    data_pivot_completo = data.pivot_table(
        index='NOME TRATADO',
        columns='ANO LETIVO',
        values='QTD_FINAL',
        aggfunc='sum',
        fill_value=0
    )
    
    # Renomear colunas para fat_{ano}
    data_pivot_completo.columns = [f'fat_{int(col)}' for col in data_pivot_completo.columns]
    data_pivot_completo = data_pivot_completo.reset_index()
    data_pivot_completo = data_pivot_completo.rename(columns={'NOME TRATADO': 'livro'})
    
    # 3. Verificar se target_year existe
    target_col = f'fat_{target_year}'
    if target_col not in data_pivot_completo.columns:
        st.warning(f"⚠️ Ano {target_year} não encontrado nos dados. Adicionando coluna vazia para previsão.")
        data_pivot_completo[target_col] = 0
    
    # 4. Identificar colunas de anos anteriores ao target_year
    colunas_fat = [col for col in data_pivot_completo.columns 
                   if col.startswith('fat_')]
    
    # Extrair anos e filtrar apenas os anteriores ao target_year
    anos_disponiveis = []
    for col in colunas_fat:
        ano = int(col.replace('fat_', ''))
        if ano < target_year:
            anos_disponiveis.append(col)
    
    colunas_fat_anteriores = sorted(anos_disponiveis)
    
    if len(colunas_fat_anteriores) == 0:
        st.error(f"❌ Nenhum histórico de faturamento anterior a {target_year} encontrado!")
        st.info(f"Anos disponíveis nos dados: {', '.join([col.replace('fat_', '') for col in colunas_fat])}")
        st.stop()
    
    # 5. FILTRO CRÍTICO: Remover livros SEM histórico adequado
    # Contar quantos anos anteriores têm valores > 0 para cada livro
    data_pivot_completo['anos_com_historico'] = (data_pivot_completo[colunas_fat_anteriores] > 0).sum(axis=1)
    
    # Filtrar livros com histórico mínimo
    mascara_historico = data_pivot_completo['anos_com_historico'] >= min_historical_years
    
    # NOVO FILTRO: Remover livros que NÃO EXISTEM no target_year (valor = 0)
    # Se o livro tem fat_target_year = 0, significa que ele não existe naquele ano
    mascara_existe_no_target = data_pivot_completo[target_col] > 0
    
    # Combinar os dois filtros: histórico suficiente E existe no target year
    mascara_final = mascara_historico & mascara_existe_no_target
    data_pivot = data_pivot_completo[mascara_final].copy()
    
    total_livros = len(data_pivot_completo)
    livros_com_historico = mascara_historico.sum()
    livros_sem_target = (~mascara_existe_no_target).sum()
    livros_validos = len(data_pivot)
    
    if livros_validos < total_livros:
        st.warning(f"⚠️ Filtrados {total_livros - livros_validos} livros:")
        if livros_com_historico < total_livros:
            st.info(f"   • {total_livros - livros_com_historico} sem histórico adequado (< {min_historical_years} anos)")
        if livros_sem_target > 0:
            st.info(f"   • {livros_sem_target} não existem em {target_year} (valor = 0)")
        st.success(f"✅ Usando {livros_validos} livros válidos (com histórico E presentes em {target_year})")
    
    # Remover coluna auxiliar
    data_pivot = data_pivot.drop(columns=['anos_com_historico'])
    data_pivot_completo = data_pivot_completo.drop(columns=['anos_com_historico'])
    
    # 6. Calcular quartis usando APENAS anos anteriores (EXCLUINDO ZEROS)
    # Zeros representam anos em que o livro não existia, não devem entrar no cálculo
    for df in [data_pivot, data_pivot_completo]:
        # Filtrar apenas valores > 0 antes de calcular quartis
        df['Q1'] = df[colunas_fat_anteriores].apply(lambda row: row[row > 0].quantile(0.25) if len(row[row > 0]) > 0 else 0, axis=1)
        df['Q2'] = df[colunas_fat_anteriores].apply(lambda row: row[row > 0].quantile(0.50) if len(row[row > 0]) > 0 else 0, axis=1)
        df['Q3'] = df[colunas_fat_anteriores].apply(lambda row: row[row > 0].quantile(0.75) if len(row[row > 0]) > 0 else 0, axis=1)
        
        # OT e PS: baseados no ano anterior
        df['ot'] = (df[f'fat_{target_year-1}'] * 1.1).round()
        df['ps'] = (df[f'fat_{target_year-1}'] * 0.95).round()
    
    # 7. Verificar target_year
    livros_com_target = (data_pivot[target_col] > 0).sum()
    
    if livros_com_target == 0:
        st.info(f"📊 Modo previsão para {target_year}: {livros_com_historico} livros com histórico")
    else:
        st.info(f"📊 Dados preparados: {livros_com_historico} livros (com histórico e target)")

    return data_pivot, data_pivot_completo


def shift_data_for_prediction(data_pivot, target_year, model_target_year):
    """
    Desloca dados no tempo para previsão futura usando modelo já treinado
    
    ESTRATÉGIA CORRIGIDA:
    - NÃO cria novas colunas (fat_2027)
    - SUBSTITUI valores nas colunas existentes (fat_2022 → fat_2026)
    - Mantém estrutura compatível com o scaler
    
    Exemplo: Prever 2027 usando modelo treinado para 2026
    - fat_2022 recebe dados de fat_2023
    - fat_2023 recebe dados de fat_2024
    - fat_2024 recebe dados de fat_2025
    - fat_2025 recebe dados de fat_2026
    
    Args:
        data_pivot: DataFrame com dados originais
        target_year: Ano que queremos prever (ex: 2027)
        model_target_year: Ano para o qual o modelo foi treinado (ex: 2026)
    
    Returns:
        data_shifted: DataFrame com dados deslocados temporalmente
    """
    data_shifted = data_pivot.copy()
    
    # Identificar colunas de faturamento disponíveis
    colunas_fat = [col for col in data_shifted.columns if col.startswith('fat_')]
    anos_disponiveis = sorted([int(col.replace('fat_', '')) for col in colunas_fat])
    
    # Calcular deslocamento: quantos anos precisamos "avançar"
    shift = target_year - model_target_year
    
    if shift > 0:
        pass  # Shift silencioso
        
        # Criar mapeamento: qual ano vai para qual coluna
        # Exemplo para shift=1: fat_2026 → fat_2025, fat_2025 → fat_2024, etc.
        mapeamento = {}
        
        # O modelo foi treinado com fat_2022 a fat_2025 (para prever 2026)
        # Precisamos mapear os anos disponíveis para essas colunas
        anos_modelo = list(range(anos_disponiveis[0], model_target_year))
        
        for i, ano_col in enumerate(anos_modelo):
            # ano_col é o ano da coluna no modelo (ex: 2022, 2023, 2024, 2025)
            # ano_dado é o ano dos dados que vamos usar (ex: 2023, 2024, 2025, 2026)
            ano_dado = ano_col + shift
            
            col_modelo = f'fat_{ano_col}'
            col_dado = f'fat_{ano_dado}'
            
            if col_dado in data_shifted.columns:
                mapeamento[col_modelo] = col_dado
        
        # Aplicar mapeamento
        for col_modelo, col_dado in mapeamento.items():
            data_shifted[col_modelo] = data_shifted[col_dado]
        
        # Recalcular quartis com as colunas do modelo
        colunas_modelo = [f'fat_{ano}' for ano in anos_modelo]
        
        if len(colunas_modelo) >= 3:
            data_shifted['Q1'] = data_shifted[colunas_modelo].apply(lambda row: row.quantile(0.25), axis=1)
            data_shifted['Q2'] = data_shifted[colunas_modelo].apply(lambda row: row.quantile(0.50), axis=1)
            data_shifted['Q3'] = data_shifted[colunas_modelo].apply(lambda row: row.quantile(0.75), axis=1)
            
            # Recalcular OT e PS baseados na última coluna disponível
            ultima_col = colunas_modelo[-1]  # fat_2025 no modelo (dados de 2026)
            
            data_shifted['ot'] = (data_shifted[ultima_col] * 1.1).round()
            data_shifted['ps'] = (data_shifted[ultima_col] * 0.95).round()
    
    return data_shifted


def encode_and_normalize_data(data_pivot, target_year):
    """
    Aplica Label Encoding e Normalização seguindo nova_base.ipynb
    
    IMPORTANTE: data_pivot já vem filtrado (apenas livros com histórico)
    pela função prepare_pivot_data
    
    Returns:
        X, y, label_encoder, scaler, scaler_y, data_pivot_encoded
    """
    data_pivot_encoded = data_pivot.copy()
    data_pivot_original = data_pivot.copy()  # GUARDAR DADOS ORIGINAIS
    target_col = f'fat_{target_year}'
    
    # FILTRO: Remover livros com target_year = 0 ANTES do treino
    # Mesmo com histórico, se não tem target, não pode treinar
    livros_validos = data_pivot_encoded[target_col] > 0
    total_livros = len(data_pivot_encoded)
    livros_com_target = livros_validos.sum()
    
    if livros_com_target == 0:
        # Caso especial: NENHUM livro tem valor (ex: 2027 puro)
        # Usar ano anterior como target para treino
        ano_anterior = target_year - 1
        col_ano_anterior = f'fat_{ano_anterior}'
        
        if col_ano_anterior in data_pivot.columns:
            # Para treino, usar dados do ano anterior como se fosse o target
            data_pivot_for_training_original = data_pivot_original.copy()
            data_pivot_for_training_original[target_col] = data_pivot_for_training_original[col_ano_anterior]
            
            # Filtrar apenas livros com valores no ano anterior
            livros_validos_treino = data_pivot_for_training_original[target_col] > 0
            data_pivot_for_training_original = data_pivot_for_training_original[livros_validos_treino].copy()
            
            st.success(f"✅ Usando {len(data_pivot_for_training_original)} livros com histórico e dados de {ano_anterior} para treino")
        else:
            st.error(f"❌ Impossível treinar: dados insuficientes")
            st.stop()
    else:
        # Caso normal: filtrar apenas livros com valores no target_year
        data_pivot_for_training_original = data_pivot_original[livros_validos].copy()
        st.success(f"✅ Treinando com {len(data_pivot_for_training_original)} livros com histórico e target válido")
    
    # 1. Label Encoding para 'livro'
    label_encoder = LabelEncoder()
    data_pivot_encoded['livro_encoded'] = label_encoder.fit_transform(data_pivot_encoded['livro'])
    data_pivot_for_training = data_pivot_for_training_original.copy()
    data_pivot_for_training['livro_encoded'] = label_encoder.transform(data_pivot_for_training['livro'])
    
    # 2. Identificar colunas numéricas (todas exceto 'livro' e 'livro_encoded')
    colunas_numericas = [col for col in data_pivot_for_training.columns 
                         if col not in ['livro', 'livro_encoded']]
    
    # 3. IMPORTANTE: Criar scaler_y COM DADOS ORIGINAIS (não normalizados)
    scaler_y = StandardScaler()
    scaler_y.fit(data_pivot_for_training_original[[target_col]])
    
    # 4. Normalização com StandardScaler (fit APENAS nos dados de treino)
    scaler = StandardScaler()
    data_pivot_for_training[colunas_numericas] = scaler.fit_transform(data_pivot_for_training[colunas_numericas])
    
    # 5. Preparar X e y (APENAS dados de treino)
    X = data_pivot_for_training.drop(columns=['livro', target_col])
    y = data_pivot_for_training[target_col]
    
    return X, y, label_encoder, scaler, scaler_y, data_pivot_encoded


@st.cache_resource
def train_xgboost_with_tuning(_X, _y, target_year):
    """
    Treina modelo XGBoost com tunagem de hiperparâmetros
    Segue a mesma lógica de nova_base.ipynb
    
    Args:
        _X: Features normalizadas
        _y: Target normalizado
        target_year: Ano alvo
    
    Returns:
        dict com modelo treinado, parâmetros e métricas
    """
    # Converter para numpy arrays
    x_pivot = _X.values
    y_pivot = _y.values
    
    # 1. Split treino/val/teste (70/15/15)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_pivot, y_pivot, test_size=0.3, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=42
    )
    
    # 2. Parâmetros iniciais (ajustados para reduzir overfitting)
    objective = "reg:squarederror"
    seed = 42
    n_estimators = 500
    learning_rate = 0.01
    gamma = 1.0
    subsample = 0.7
    colsample_bytree = 0.7
    reg_alpha = 10
    reg_lambda = 10
    
    parameters = {
        'objective': objective,
        'seed': seed,
        'n_estimators': n_estimators,
        'learning_rate': learning_rate,
        'gamma': gamma,
        'subsample': subsample,
        'colsample_bytree': colsample_bytree,
        'reg_alpha': reg_alpha,
        'reg_lambda': reg_lambda
    }
    
    scores = []
    
    # ETAPA 1: max_depth e min_child_weight
    cv_params = {
        'max_depth': [2, 3, 4],
        'min_child_weight': [5, 7, 10, 15]
    }
    
    gbm = GridSearchCV(
        xgb.XGBRegressor(**parameters),
        param_grid=cv_params,
        scoring="neg_mean_squared_error",
        cv=5,
        verbose=0
    )
    gbm.fit(x_train, y_train)
    
    max_depth = gbm.best_params_['max_depth']
    min_child_weight = gbm.best_params_['min_child_weight']
    parameters['max_depth'] = max_depth
    parameters['min_child_weight'] = min_child_weight
    scores.append(gbm.best_score_)
    
    # ETAPA 2: Refinamento
    cv_params = {
        'max_depth': [max_depth-1, max_depth, max_depth+1],
        'min_child_weight': [max(1, min_child_weight-1), min_child_weight, min_child_weight+1]
    }
    
    gbm = GridSearchCV(
        xgb.XGBRegressor(**parameters),
        param_grid=cv_params,
        scoring="neg_mean_squared_error",
        cv=5,
        verbose=0
    )
    gbm.fit(x_train, y_train)
    
    max_depth = gbm.best_params_['max_depth']
    min_child_weight = gbm.best_params_['min_child_weight']
    parameters['max_depth'] = max_depth
    parameters['min_child_weight'] = min_child_weight
    scores.append(gbm.best_score_)
    
    # ETAPA 3: gamma
    cv_params = {'gamma': [i/10.0 for i in range(0, 10, 2)]}
    
    gbm = GridSearchCV(
        xgb.XGBRegressor(
            objective=objective, seed=seed, n_estimators=n_estimators,
            max_depth=max_depth, min_child_weight=min_child_weight,
            learning_rate=learning_rate, subsample=subsample,
            colsample_bytree=colsample_bytree, reg_alpha=reg_alpha,
            reg_lambda=reg_lambda
        ),
        param_grid=cv_params,
        scoring="neg_mean_squared_error",
        cv=5,
        verbose=0
    )
    gbm.fit(x_train, y_train)
    
    gamma = gbm.best_params_['gamma']
    parameters['gamma'] = gamma
    scores.append(gbm.best_score_)
    
    # ETAPA 4: subsample e colsample_bytree
    cv_params = {
        'subsample': [i/10.0 for i in range(5, 9)],
        'colsample_bytree': [i/10.0 for i in range(5, 9)]
    }
    
    gbm = GridSearchCV(
        xgb.XGBRegressor(
            objective=objective, seed=seed, n_estimators=n_estimators,
            max_depth=max_depth, min_child_weight=min_child_weight,
            learning_rate=learning_rate, gamma=gamma,
            reg_alpha=reg_alpha, reg_lambda=reg_lambda
        ),
        param_grid=cv_params,
        scoring="neg_mean_squared_error",
        cv=5,
        verbose=0
    )
    gbm.fit(x_train, y_train)
    
    subsample = gbm.best_params_['subsample']
    colsample_bytree = gbm.best_params_['colsample_bytree']
    parameters['subsample'] = subsample
    parameters['colsample_bytree'] = colsample_bytree
    scores.append(gbm.best_score_)
    
    # ETAPA 5: Regularização
    cv_params = {
        'reg_alpha': [1e-5, 1e-2, 0.1, 1, 10],
        'reg_lambda': [1e-5, 1e-2, 0.1, 1, 10]
    }
    
    gbm = GridSearchCV(
        xgb.XGBRegressor(
            objective=objective, seed=seed, n_estimators=n_estimators,
            max_depth=max_depth, min_child_weight=min_child_weight,
            learning_rate=learning_rate, gamma=gamma,
            colsample_bytree=colsample_bytree, subsample=subsample
        ),
        param_grid=cv_params,
        scoring="neg_mean_squared_error",
        cv=5,
        verbose=0
    )
    gbm.fit(x_train, y_train)
    
    reg_alpha = gbm.best_params_['reg_alpha']
    reg_lambda = gbm.best_params_['reg_lambda']
    parameters['reg_alpha'] = reg_alpha
    parameters['reg_lambda'] = reg_lambda
    scores.append(gbm.best_score_)
    
    # 3. Treinar modelo final com parâmetros otimizados
    trainDMat = xgb.DMatrix(data=x_train, label=y_train)
    valDMat = xgb.DMatrix(data=x_val, label=y_val)
    testDMat = xgb.DMatrix(data=x_test, label=y_test)
    
    parameters['eta'] = learning_rate
    parameters['eval_metric'] = 'rmse'
    
    num_boost_round = 3000
    early_stopping_rounds = 10
    
    # Cross-validation para encontrar melhor número de árvores
    xgbCV = xgb.cv(
        params=parameters,
        dtrain=trainDMat,
        num_boost_round=num_boost_round,
        nfold=5,
        metrics={'rmse'},
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
        seed=seed
    )
    
    num_boost_round = len(xgbCV)
    
    # Treinar modelo final
    xgbFinal = xgb.train(
        params=parameters,
        dtrain=trainDMat,
        num_boost_round=num_boost_round,
        evals=[(trainDMat, 'train'), (valDMat, 'val'), (testDMat, 'test')],
        verbose_eval=False
    )
    
    # 4. Calcular métricas
    y_train_pred = xgbFinal.predict(trainDMat)
    y_val_pred = xgbFinal.predict(valDMat)
    y_test_pred = xgbFinal.predict(testDMat)
    
    metrics = {
        'train': {
            'mse': mean_squared_error(y_train, y_train_pred),
            'rmse': mean_squared_error(y_train, y_train_pred)**0.5,
            'mae': mean_absolute_error(y_train, y_train_pred),
            'r2': r2_score(y_train, y_train_pred)
        },
        'val': {
            'mse': mean_squared_error(y_val, y_val_pred),
            'rmse': mean_squared_error(y_val, y_val_pred)**0.5,
            'mae': mean_absolute_error(y_val, y_val_pred),
            'r2': r2_score(y_val, y_val_pred)
        },
        'test': {
            'mse': mean_squared_error(y_test, y_test_pred),
            'rmse': mean_squared_error(y_test, y_test_pred)**0.5,
            'mae': mean_absolute_error(y_test, y_test_pred),
            'r2': r2_score(y_test, y_test_pred)
        }
    }
    
    # Mensagem simplificada de sucesso
    st.success("✅ Modelo XGBoost treinado com sucesso!")
    
    return {
        'model': xgbFinal,
        'parameters': parameters,
        'metrics': metrics,
        'scores_evolution': scores,
        'target_year': target_year,
        'num_trees': num_boost_round
    }


def predict_all_books(data_pivot, label_encoder, scaler, scaler_y, model_dict, X_columns, target_year, model_target_year):
    """
    Faz previsões para TODOS os livros de uma vez
    
    Args:
        data_pivot: DataFrame original (não normalizado)
        label_encoder: LabelEncoder do livro
        scaler: StandardScaler das features
        scaler_y: StandardScaler do target
        model_dict: Dicionário com modelo treinado
        X_columns: Lista de colunas usadas no treino
        target_year: Ano que queremos prever
        model_target_year: Ano para o qual o modelo foi treinado
    
    Returns:
        DataFrame com todas as previsões
    """
    # Se target_year != model_target_year, aplicar deslocamento temporal
    if target_year != model_target_year:
        data_pivot_to_use = shift_data_for_prediction(data_pivot, target_year, model_target_year)
    else:
        data_pivot_to_use = data_pivot
    
    target_col = f'fat_{target_year}'
    
    resultados = []
    
    for idx in range(len(data_pivot_to_use)):
        livro_nome = data_pivot_to_use.iloc[idx]['livro']
        livro_original = data_pivot_to_use.iloc[[idx]].copy()
        
        # Encoding e normalização
        livro_temp = livro_original.copy()
        livro_temp['livro_encoded'] = label_encoder.transform(livro_temp['livro'])
        
        # Identificar colunas numéricas que precisam ser normalizadas
        # (excluir livro_encoded que não foi normalizado no treino)
        colunas_numericas_para_normalizar = [col for col in X_columns if col != 'livro_encoded']
        
        # Verificar se todas as colunas necessárias existem
        colunas_faltando = [col for col in colunas_numericas_para_normalizar if col not in livro_temp.columns]
        
        if colunas_faltando:
            st.error(f"❌ Colunas faltando: {colunas_faltando}")
            continue
        
        # Normalizar apenas as colunas numéricas necessárias
        # Usar as colunas do scaler que estão em X_columns
        colunas_do_scaler = scaler.feature_names_in_.tolist()
        colunas_para_normalizar = [col for col in colunas_numericas_para_normalizar 
                                   if col in colunas_do_scaler]
        
        # Preparar dados para scaler na ordem correta
        dados_para_scaler = livro_temp[colunas_do_scaler]
        dados_normalizados = scaler.transform(dados_para_scaler)
        
        # Atualizar apenas as colunas normalizadas
        for i, col in enumerate(colunas_do_scaler):
            if col in colunas_para_normalizar:
                livro_temp[col] = dados_normalizados[0][i]
        
        # Fazer previsão usando X_columns
        X_livro = livro_temp[X_columns].values
        dmatrix = xgb.DMatrix(data=X_livro)
        pred_normalizada = model_dict['model'].predict(dmatrix)[0]
        pred_real = scaler_y.inverse_transform([[pred_normalizada]])[0][0]
        
        # Valor real
        valor_real = livro_original[target_col].values[0] if target_col in livro_original.columns else 0
        tem_valor_real = valor_real > 0
        
        # Pegar ano anterior para comparação
        ano_anterior = target_year - 1
        ano_anterior_col = f'fat_{ano_anterior}'
        valor_ano_anterior = livro_original[ano_anterior_col].values[0] if ano_anterior_col in livro_original.columns else 0
        
        # Calcular cenários otimista e pessimista
        if valor_ano_anterior > 0:
            tiragem_otimista = valor_ano_anterior * 1.05   # +5%
            tiragem_pessimista = valor_ano_anterior * 0.95  # -5%
            variacao_percentual = ((pred_real / valor_ano_anterior) - 1) * 100
        else:
            tiragem_otimista = None
            tiragem_pessimista = None
            variacao_percentual = None
        
        # Erro (se houver valor real)
        erro_absoluto = abs(pred_real - valor_real) if tem_valor_real else None
        erro_percentual = ((erro_absoluto / valor_real) * 100) if tem_valor_real and valor_real > 0 else None
        
        resultados.append({
            'Livro': livro_nome,
            f'Previsão {target_year}': round(pred_real, 0),
            f'Real {target_year}': round(valor_real, 0) if tem_valor_real else None,
            f'Base {ano_anterior}': round(valor_ano_anterior, 0) if valor_ano_anterior > 0 else None,
            'Variação %': round(variacao_percentual, 2) if variacao_percentual is not None else None,
            'Tiragem Otimista (+5%)': round(tiragem_otimista, 0) if tiragem_otimista is not None else None,
            'Tiragem Pessimista (-5%)': round(tiragem_pessimista, 0) if tiragem_pessimista is not None else None,
            'Erro Absoluto': round(erro_absoluto, 0) if erro_absoluto is not None else None,
            'Erro %': round(erro_percentual, 2) if erro_percentual is not None else None,
            'Q1': round(livro_original['Q1'].values[0], 0),
            'Q2': round(livro_original['Q2'].values[0], 0),
            'Q3': round(livro_original['Q3'].values[0], 0)
        })
    
    return pd.DataFrame(resultados)


def predict_for_book(livro_nome, data_pivot, data_pivot_encoded, label_encoder, 
                     scaler, scaler_y, model_dict, X_columns, target_year, model_target_year):
    """
    Faz previsão para um livro específico
    
    Args:
        livro_nome: Nome do livro
        data_pivot: DataFrame original (não normalizado)
        data_pivot_encoded: DataFrame normalizado
        label_encoder: LabelEncoder do livro
        scaler: StandardScaler das features
        scaler_y: StandardScaler do target
        model_dict: Dicionário com modelo treinado
        X_columns: Lista de colunas usadas no treino
        target_year: Ano que queremos prever
        model_target_year: Ano para o qual o modelo foi treinado
    
    Returns:
        pred_real, info_dict
    """
    # 1. Verificar se livro existe
    if livro_nome not in data_pivot['livro'].values:
        st.error(f"❌ Livro '{livro_nome}' não encontrado!")
        return None, None
    
    # 2. GUARDAR dados originais para histórico (ANTES de qualquer shift)
    idx_livro_original = data_pivot[data_pivot['livro'] == livro_nome].index[0]
    livro_historico_original = data_pivot.iloc[[idx_livro_original]].copy()
    
    # 3. Aplicar shift se necessário (para previsão)
    if target_year != model_target_year:
        data_pivot_to_use = shift_data_for_prediction(data_pivot, target_year, model_target_year)
    else:
        data_pivot_to_use = data_pivot
    
    # 4. Encontrar índice do livro nos dados shiftados
    idx_livro = data_pivot_to_use[data_pivot_to_use['livro'] == livro_nome].index[0]
    
    # 5. Buscar dados para previsão (podem estar shiftados)
    livro_original = data_pivot_to_use.iloc[[idx_livro]].copy()
    
    # 5. Criar versão para encoding/normalização
    livro_temp = livro_original.copy()
    
    # 6. Encoding do livro
    livro_temp['livro_encoded'] = label_encoder.transform(livro_temp['livro'])
    
    # 7. Normalizar usando mesma lógica do predict_all_books
    colunas_numericas_para_normalizar = [col for col in X_columns if col != 'livro_encoded']
    colunas_do_scaler = scaler.feature_names_in_.tolist()
    
    dados_para_scaler = livro_temp[colunas_do_scaler]
    dados_normalizados = scaler.transform(dados_para_scaler)
    
    for i, col in enumerate(colunas_do_scaler):
        if col in colunas_numericas_para_normalizar:
            livro_temp[col] = dados_normalizados[0][i]
    
    # 8. Selecionar features corretas (mesmas do X de treino)
    X_livro = livro_temp[X_columns].values
    
    # 9. Fazer previsão (normalizada)
    dmatrix = xgb.DMatrix(data=X_livro)
    pred_normalizada = model_dict['model'].predict(dmatrix)[0]
    
    # 10. Desnormalizar previsão
    pred_real = scaler_y.inverse_transform([[pred_normalizada]])[0][0]
    
    # 11. Informações do livro
    target_col = f'fat_{target_year}'
    
    # Para rolling window, não mostrar valor real de anos futuros
    if target_year > model_target_year:
        valor_real = 0
        tem_valor_real = False
    else:
        # IMPORTANTE: Usar dados ORIGINAIS (não shiftados) para valor real
        # Garante que erro seja calculado com valores reais, não normalizados
        valor_real = livro_historico_original[target_col].values[0] if target_col in livro_historico_original.columns else 0
        tem_valor_real = valor_real > 0
    
    # Construir histórico usando dados ORIGINAIS (não shiftados)
    # Isso garante que o gráfico mostre os valores reais históricos
    colunas_fat = [col for col in livro_historico_original.columns if col.startswith('fat_')]
    historico = {}
    valores_historicos = []

    for col in sorted(colunas_fat):
        ano = col.replace('fat_', '')
        valor = livro_historico_original[col].values[0]
        # Incluir no histórico apenas se tiver valor
        if valor > 0 or int(ano) < target_year:
            historico[ano] = valor
            if valor > 0 and int(ano) < target_year:
                valores_historicos.append(valor) 
    
    media_historica = np.mean(valores_historicos) if len(valores_historicos) > 0 else 0
    desvio_padrao = np.std(valores_historicos) if len(valores_historicos) > 1 else 0
    
    # Calcular máximo e mínimo dos valores históricos
    max_historico = np.max(valores_historicos) if len(valores_historicos) > 0 else 0
    min_historico = np.min(valores_historicos) if len(valores_historicos) > 0 else 0
    
    info_dict = {
        'livro': livro_nome,
        'previsao': pred_real,
        'valor_real': valor_real,
        'tem_valor_real': tem_valor_real,
        'erro_absoluto': abs(pred_real - valor_real) if tem_valor_real else None,
        'erro_percentual': abs(pred_real - valor_real) / valor_real * 100 if tem_valor_real else None,
        'Q1': livro_original['Q1'].values[0],
        'Q2': livro_original['Q2'].values[0],
        'Q3': livro_original['Q3'].values[0],
        'ot': livro_original['ot'].values[0],
        'ps': livro_original['ps'].values[0],
        'media': media_historica,
        'desvio_padrao': desvio_padrao,
        'max_historico': max_historico,
        'min_historico': min_historico,
        'historico': historico
    }
    
    return pred_real, info_dict


# ============================================================================
# INTERFACE STREAMLIT
# ============================================================================

def main():
    # Configuração da página
    st.set_page_config(
        page_title="Previsão de Tiragem Poliedro",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("Sistema de Previsão de Tiragem")
    st.markdown("---")
    
    # ========================================================================
    # SIDEBAR - CONTROLES
    # ========================================================================
    
    with st.sidebar:
        st.header("⚙️ Configurações")
        
        # Seleção do ano-alvo
        target_year = st.selectbox(
            "🎯 Ano Alvo para Previsão",
            options=[2025, 2026, 2027],
            index=1,  # Default: 2026
            help="Selecione o ano que deseja prever"
        )
        
        # Upload de novos dados (opcional)
        uploaded_file = st.file_uploader(
            "📁 Upload Novos Dados (Opcional)",
            type=['csv'],
            help="Adicione dados atualizados (mesmo formato que TiragemDados.csv)"
        )
        
        st.markdown("---")
        
        # Botão de retreino
        if st.button("🔄 Retreinar Modelo", type="primary"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
    
    # ========================================================================
    # CARREGAR E PROCESSAR DADOS
    # ========================================================================
    
    # Caminho padrão dos dados
    CURRENT_DIR = os.getcwd()
    data_path = os.path.join(CURRENT_DIR, "data", "TiragemDados.csv")
    
    # Verificar se arquivo existe
    if not os.path.exists(data_path) and uploaded_file is None:
        st.error(f"❌ Arquivo não encontrado: {data_path}")
        st.info("👉 Faça upload de um arquivo CSV na barra lateral")
        st.stop()
    
    # Carregar dados
    if uploaded_file is not None:
        data = load_data(uploaded_file)
    else:
        data = load_data(data_path)
    
    # ========================================================================
    # PREPARAR DADOS - Sempre treina para 2026 como base
    # ========================================================================
    
    # Para anos futuros (2027+), sempre treinamos modelo para 2026
    # e depois usamos deslocamento temporal
    model_target_year = 2026 if target_year >= 2027 else target_year
    
    # Preparar dados pivot (retorna 2 DataFrames: filtrado para treino e completo para previsão)
    data_pivot, data_pivot_completo = prepare_pivot_data(data, model_target_year, min_historical_years=2)
    
    # IMPORTANTE: Para previsões, usar APENAS data_pivot (livros com histórico)
    # Isso garante que label_encoder conhece todos os livros
    data_pivot_para_previsao = data_pivot.copy()
    
    # Encoding e normalização
    X, y, label_encoder, scaler, scaler_y, data_pivot_encoded = encode_and_normalize_data(
        data_pivot, model_target_year
    )

    # ========================================================================
    # TREINAR MODELO (AUTO-CACHE)
    # ========================================================================
    
    need_training = False
    
    if 'model_dict' not in st.session_state:
        need_training = True
    elif st.session_state.get('model_target_year') != model_target_year:
        need_training = True
        st.cache_resource.clear()
        # Limpar previsões antigas quando mudar o ano
        if 'df_previsoes' in st.session_state:
            del st.session_state['df_previsoes']
        if 'last_prediction' in st.session_state:
            del st.session_state['last_prediction']
    
    if need_training:
        with st.spinner("⏳ Treinando modelo XGBoost com tunagem de hiperparâmetros... Isso pode levar alguns minutos."):
            model_dict = train_xgboost_with_tuning(X, y, model_target_year)
            st.session_state['model_dict'] = model_dict
            st.session_state['model_target_year'] = model_target_year
            st.session_state['target_year'] = target_year
            st.session_state['X_columns'] = X.columns.tolist()
            st.session_state['data_pivot'] = data_pivot_para_previsao
            st.session_state['data_pivot_encoded'] = data_pivot_encoded
            st.session_state['label_encoder'] = label_encoder
            st.session_state['scaler'] = scaler
            st.session_state['scaler_y'] = scaler_y
        st.success(f"✅ Modelo treinado para {model_target_year}!")
        if target_year != model_target_year:
            st.info(f"📊 Este modelo será usado para prever {target_year} via rolling window")
    else:
        model_dict = st.session_state['model_dict']
        model_target_year = st.session_state['model_target_year']
        X_columns = st.session_state['X_columns']
        data_pivot = st.session_state['data_pivot']
        data_pivot_encoded = st.session_state['data_pivot_encoded']
        label_encoder = st.session_state['label_encoder']
        scaler = st.session_state['scaler']
        scaler_y = st.session_state['scaler_y']
    
    st.markdown("---")
    
    # ========================================================================
    # INTERFACE DE PREVISÃO
    # ========================================================================
    
    # Criar tabs para diferentes modos
    tab1, tab2 = st.tabs(["📊 Previsões em Massa", "🔍 Análise Individual"])
    
    # ========================================================================
    # TAB 1: PREVISÕES PARA TODOS OS LIVROS
    # ========================================================================
    
    with tab1:
        st.header(f"📊 Previsões para Todos os Livros - {target_year}")
        
        col1, col2 = st.columns([1, 4])
        
        with col1:
            if st.button("🚀 Gerar Previsões", type="primary"):
                # Usar data_pivot (apenas livros com histórico válido)
                with st.spinner(f"⏳ Gerando previsões para {len(st.session_state['data_pivot'])} livros..."):
                    df_previsoes = predict_all_books(
                        st.session_state['data_pivot'],
                        st.session_state['label_encoder'],
                        st.session_state['scaler'],
                        st.session_state['scaler_y'],
                        st.session_state['model_dict'],
                        st.session_state['X_columns'],
                        target_year,
                        st.session_state['model_target_year']
                    )
                    st.session_state['df_previsoes'] = df_previsoes
                st.success(f"✅ {len(df_previsoes)} previsões geradas!")
        
        with col2:
            st.markdown("")
        
        # Exibir resultados se já foram gerados
        if 'df_previsoes' in st.session_state:
            df_previsoes = st.session_state['df_previsoes']
            
            # Verificar se o DataFrame tem as colunas corretas para o target_year atual
            expected_col = f'Previsão {target_year}'
            if expected_col not in df_previsoes.columns:
                st.warning(f"⚠️ As previsões foram geradas para um ano diferente. Clique em '🚀 Gerar Previsões' novamente.")
                del st.session_state['df_previsoes']
            else:
                # Métricas gerais
                st.markdown("---")
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.metric(
                        "📚 Total de Livros",
                        f"{len(df_previsoes):,}",
                        help="Total de livros com previsão"
                    )
                
                with col2:
                    previsao_total = df_previsoes[f'Previsão {target_year}'].sum()
                    st.metric(
                        f"📈 Previsão Total {target_year}",
                        f"{previsao_total:,.0f}",
                        help="Soma de todas as previsões"
                    )
                
                with col3:
                    if df_previsoes[f'Real {target_year}'].notna().any():
                        real_total = df_previsoes[f'Real {target_year}'].sum()
                        st.metric(
                            f"📊 Real Total {target_year}",
                            f"{real_total:,.0f}",
                            help="Soma de todos os valores reais (se disponível)"
                        )
                    else:
                        st.metric(
                            f"📊 Real Total {target_year}",
                            "N/A",
                            help="Valores reais ainda não disponíveis"
                        )
                
                with col4:
                    media_variacao = df_previsoes['Variação %'].mean()
                    st.metric(
                        "📊 Variação Média",
                        f"{media_variacao:+.1f}%",
                        help="Variação média em relação ao ano anterior"
                    )
                
                with col5:
                    if df_previsoes['Erro %'].notna().any():
                        erro_medio = df_previsoes['Erro Absoluto'].mean()
                        st.metric(
                            "📉 Erro Absoluto Médio",
                            f"{erro_medio:.1f}",
                            help="Erro Absoluto (Previsão - Real)"
                        )
                    else:
                        st.metric(
                            "📉 Erro Médio",
                            "N/A",
                            help="Calculado quando valores reais estiverem disponíveis"
                        )
                
                # Filtros e ordenação
                st.markdown("---")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    filtro_texto = st.text_input("🔍 Buscar livro:", placeholder="Digite o nome do livro...")
                
                with col2:
                    ordenar_por = st.selectbox(
                        "📊 Ordenar por:",
                        [f'Previsão {target_year}', 'Variação %', 'Livro', 'Q2', 'Q3']
                    )
                
                with col3:
                    ordem = st.selectbox("🔽 Ordem:", ["Decrescente", "Crescente"])
                
                # Aplicar filtros
                df_filtrado = df_previsoes.copy()
                if filtro_texto:
                    df_filtrado = df_filtrado[df_filtrado['Livro'].str.contains(filtro_texto, case=False, na=False)]
                
                # Ordenar
                df_filtrado = df_filtrado.sort_values(
                    by=ordenar_por, 
                    ascending=(ordem == "Crescente")
                )
                
                # Tabela de previsões
                st.markdown("---")
                st.subheader(f"📋 Tabela de Previsões ({len(df_filtrado)} livros)")
                
                # Formatar DataFrame para exibição
                df_display = df_filtrado.copy()
                
                # Formatar colunas numéricas
                for col in df_display.columns:
                    if col != 'Livro' and col != 'Variação %' and col != 'Erro %':
                        df_display[col] = df_display[col].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A")
                    elif col in ['Variação %', 'Erro %']:
                        df_display[col] = df_display[col].apply(lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A")
                
                st.dataframe(
                    df_display,
                    hide_index=True,
                    width="stretch",
                    height=400
                )
                
                # Botão de download
                st.markdown("---")
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    csv = df_previsoes.to_csv(index=False, encoding='utf-8-sig')
                    st.download_button(
                        label="📥 Baixar Previsões (.csv)",
                        data=csv,
                        file_name=f"previsoes_tiragem_{target_year}.csv",
                        mime="text/csv",
                        type="primary"
                    )
    
    # ========================================================================
    # TAB 2: ANÁLISE INDIVIDUAL (código existente)
    # ========================================================================
    
    with tab2:
        st.header(f"🔍 Análise Detalhada por Livro - {target_year}")
        st.markdown("### 🔬 Análise Detalhada Completa")
        st.info("💡 Para ver o histórico completo, gráfico de evolução e análise de cenários, selecione um livro e clique em Prever.")
        
        # Busca de livro
        busca_livro = st.text_input(
            "🔍 Buscar livro:",
            placeholder="Digite o nome do livro para filtrar...",
            help="Digite parte do nome do livro para filtrar a lista",
            key="busca_analise_individual"
        )
        
        # Filtrar livros com base na busca (usar data_pivot - apenas livros válidos)
        todos_livros = sorted(data_pivot['livro'].unique())
        if busca_livro:
            livros_filtrados = [livro for livro in todos_livros 
                               if busca_livro.lower() in livro.lower()]
        else:
            livros_filtrados = todos_livros
        
        # Seleção de livro
        col1, col2 = st.columns([3, 1])
    
        with col1:
            if len(livros_filtrados) > 0:
                livro_selecionado = st.selectbox(
                    "📖 Selecione o Livro:",
                    options=livros_filtrados,
                    help="Escolha o livro para ver a previsão"
                )
            else:
                st.warning("⚠️ Nenhum livro encontrado com esse filtro")
                livro_selecionado = None
    
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if livro_selecionado and st.button("🔮 Prever", type="primary", key="btn_prever_individual"):
                # Fazer previsão (usar data_pivot - apenas livros válidos)
                pred, info = predict_for_book(
                    livro_selecionado,
                    data_pivot,
                    data_pivot_encoded,
                    label_encoder,
                    scaler,
                    scaler_y,
                    model_dict,
                    X_columns,
                    target_year,
                    model_target_year
                )
                
                if pred is not None:
                    st.session_state['last_prediction'] = (pred, info)
        
        # Exibir resultado da previsão
        if 'last_prediction' in st.session_state:
            pred, info = st.session_state['last_prediction']
            
            st.success(f"✅ Previsão calculada para **{info['livro']}**")
            
            # Métricas principais
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label=f"🎯 Previsão {target_year}",
                    value=f"{pred:,.0f}",
                    help="Previsão do modelo XGBoost"
                )
            
            with col2:
                if info['tem_valor_real']:
                    st.metric(
                        label="📊 Valor Real",
                        value=f"{info['valor_real']:,.0f}",
                        help="Valor real registrado nos dados"
                    )
                else:
                    st.metric(
                        label="📊 Valor Real",
                        value="N/A",
                        help=f"Valor real para {target_year} ainda não disponível"
                    )
            
            with col3:
                if info['tem_valor_real'] and info['erro_absoluto'] is not None:
                    st.metric(
                        label="📉 Erro Absoluto",
                        value=f"{info['erro_absoluto']:,.0f}",
                        delta=f"{info['erro_percentual']:.1f}%",
                        delta_color="inverse",
                        help="Diferença entre previsão e real"
                    )
                else:
                    st.metric(
                        label="📉 Erro",
                        value="N/A",
                        help="Erro só pode ser calculado quando valor real está disponível"
                    )
            
            with col4:
                st.metric(
                    label="📈 Média",
                    value=f"{info['media']:,.0f}",
                    help="Média histórica"
                )
            
            # Detalhes adicionais
            st.markdown("---")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("📊 Histórico de Tiragem")
                
                # Preparar dados para o gráfico
                anos = list(info['historico'].keys())
                valores = list(info['historico'].values())
                
                # Criar gráfico de barras
                fig = go.Figure()
                
                # Separar anos históricos (barras azuis) do target_year
                # Para rolling window (2027+), incluir TODOS os anos até model_target_year (incluindo ele)
                # pois são dados reais disponíveis
                if target_year > model_target_year:
                    # Rolling window: mostrar até model_target_year (inclusive)
                    # Ex: para 2027, mostrar 2022-2026
                    anos_para_grafico = [ano for ano in anos if int(ano) <= model_target_year]
                else:
                    # Normal: mostrar todos os anos anteriores ao target
                    anos_para_grafico = [ano for ano in anos if int(ano) < target_year]
                
                valores_para_grafico = [info['historico'][ano] for ano in anos_para_grafico]
                
                # Barras dos anos históricos (azul)
                if len(anos_para_grafico) > 0:
                    fig.add_trace(go.Bar(
                        x=anos_para_grafico,
                        y=valores_para_grafico,
                        name='Histórico',
                        marker_color='#1f77b4',
                        text=valores_para_grafico,
                        texttemplate='%{text:,.0f}',
                        textposition='outside',
                        hovertemplate='Ano: %{x}<br>Tiragem: %{y:,.0f}<extra></extra>'
                    ))
                
                # Se target_year tem valor real, adicionar barra verde
                if info['tem_valor_real']:
                    fig.add_trace(go.Bar(
                        x=[str(target_year)],
                        y=[info['valor_real']],
                        name='Real (Target)',
                        marker_color='#2ca02c',
                        text=[info['valor_real']],
                        texttemplate='%{text:,.0f}',
                        textposition='outside',
                        hovertemplate='Ano: %{x}<br>Tiragem Real: %{y:,.0f}<extra></extra>'
                    ))
                
                # Adicionar marcador da previsão (sempre mostrar)
                fig.add_trace(go.Scatter(
                    x=[str(target_year)],
                    y=[pred],
                    mode='markers+text',
                    name=f'Previsão {target_year}',
                    marker=dict(color='#ff7f0e', size=15, symbol='diamond'),
                    text=[f'{pred:,.0f}'],
                    textposition='top center',
                    hovertemplate='Previsão: %{y:,.0f}<extra></extra>'
                ))
                
                fig.update_layout(
                    title=f'Evolução da Tiragem - Previsão para {target_year}',
                    xaxis_title='Ano',
                    yaxis_title='Tiragem',
                    hovermode='x unified',
                    showlegend=True,
                    height=400,
                    bargap=0.2
                )
                
                st.plotly_chart(fig, width="stretch")
                
                # Legenda adaptada
                if info['tem_valor_real']:
                    st.caption(f"🔵 Anos históricos | 🟢 Valor real de {target_year} | 🟠 Previsão do modelo")
                else:
                    st.caption(f"🔵 Anos históricos (até {model_target_year-1}) | 🟠 Previsão para {target_year}")
            
            with col2:
                st.subheader("📈 Análise de Cenários")
                
                # Pegar valor do ano anterior ao target_year
                ano_anterior = target_year - 1
                ano_anterior_str = str(ano_anterior)
                
                if ano_anterior_str in info['historico']:
                    valor_ano_anterior = info['historico'][ano_anterior_str]
                    
                    # Calcular cenários
                    cenario_otimista = valor_ano_anterior * 1.05  # +5%
                    cenario_pessimista = valor_ano_anterior * 0.95  # -5%
                    
                    st.markdown(f"**Base:** {ano_anterior}")
                    st.metric(
                        label=f"Tiragem {ano_anterior}",
                        value=f"{valor_ano_anterior:,.0f}",
                        help=f"Tiragem base de {ano_anterior}",
                        label_visibility="collapsed"
                    )
                    
                    st.markdown("---")
                    
                    st.markdown("**🟢 Cenário Otimista (+5%)**")
                    st.metric(
                        label="Otimista",
                        value=f"{cenario_otimista:,.0f}",
                        delta=f"+{(cenario_otimista - valor_ano_anterior):,.0f}",
                        delta_color="normal",
                        label_visibility="collapsed"
                    )
                    
                    st.markdown("**🔴 Cenário Pessimista (-5%)**")
                    st.metric(
                        label="Pessimista",
                        value=f"{cenario_pessimista:,.0f}",
                        delta=f"{(cenario_pessimista - valor_ano_anterior):,.0f}",
                        delta_color="inverse",
                        label_visibility="collapsed"
                    )
                    
                    st.markdown("---")
                    
                    # Comparar previsão com cenários
                    st.markdown("**🎯 Previsão do Modelo**")
                    st.metric(
                        label="Previsão",
                        value=f"{pred:,.0f}",
                        delta=f"{((pred / valor_ano_anterior - 1) * 100):+.1f}%",
                        delta_color="normal" if pred >= valor_ano_anterior else "inverse",
                        label_visibility="collapsed"
                    )
                    
                    # Classificação da previsão
                    if pred >= cenario_otimista:
                        classificacao = "🚀 Muito Otimista"
                        cor = "green"
                    elif pred >= valor_ano_anterior:
                        classificacao = "📈 Otimista"
                        cor = "lightgreen"
                    elif pred >= cenario_pessimista:
                        classificacao = "📉 Pessimista"
                        cor = "orange"
                    else:
                        classificacao = "⚠️ Muito Pessimista"
                        cor = "red"
                    
                    st.markdown(f"**Classificação:** :{cor}[{classificacao}]")
                else:
                    st.warning(f"Dados de {ano_anterior} não disponíveis para análise de cenários")
            
            # Quartis e métricas abaixo do gráfico
            st.markdown("---")
            st.subheader("📈 Estatísticas Históricas")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric(
                    "Q1 (25%)", 
                    f"{info['Q1']:,.0f}",
                    help="1º Quartil - 25% dos valores históricos (excluindo zeros) estão abaixo deste valor"
                )
            with col2:
                st.metric(
                    "Q2 (Mediana)", 
                    f"{info['Q2']:,.0f}",
                    help="Mediana - 50% dos valores históricos (excluindo zeros) estão abaixo deste valor"
                )
            with col3:
                st.metric(
                    "Q3 (75%)", 
                    f"{info['Q3']:,.0f}",
                    help="3º Quartil - 75% dos valores históricos (excluindo zeros) estão abaixo deste valor"
                )
            with col4:
                st.metric(
                    "Desvio Padrão", 
                    f"{info['desvio_padrao']:,.0f}",
                    help="Desvio padrão dos valores históricos - mede a dispersão dos dados"
                )
            with col5:
                st.metric(
                    "Amplitude", 
                    f"{info['max_historico'] - info['min_historico']:,.0f}",
                    help=f"Diferença entre máximo ({info['max_historico']:,.0f}) e mínimo ({info['min_historico']:,.0f})"
                )
            
            # Informação sobre anos usados nos quartis
            anos_usados = [ano for ano in info['historico'].keys() if int(ano) < target_year]
            st.caption(f"ℹ️ Quartis calculados com base nos anos: {', '.join(anos_usados)}")
    
    # ========================================================================
    # INFORMAÇÕES DO MODELO
    # ========================================================================
    
    st.markdown("---")
    
    with st.expander("ℹ️ Informações do Modelo"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Parâmetros Otimizados")
            params = model_dict['parameters']
            st.code(f"""
                max_depth: {params['max_depth']}
                min_child_weight: {params['min_child_weight']}
                gamma: {params['gamma']}
                subsample: {params['subsample']}
                colsample_bytree: {params['colsample_bytree']}
                reg_alpha: {params['reg_alpha']}
                reg_lambda: {params['reg_lambda']}
                n_trees: {model_dict['num_trees']}
                learning_rate: {params['learning_rate']}
            """)
        
        with col2:
            st.markdown("### 📊 Métricas de Performance")
            metrics = model_dict['metrics']
            st.code(f"""
                TREINO:
                RMSE: {metrics['train']['rmse']:.4f}
                MAE: {metrics['train']['mae']:.4f}
                R²: {metrics['train']['r2']:.4f}

                VALIDAÇÃO:
                RMSE: {metrics['val']['rmse']:.4f}
                MAE: {metrics['val']['mae']:.4f}
                R²: {metrics['val']['r2']:.4f}

                TESTE:
                RMSE: {metrics['test']['rmse']:.4f}
                MAE: {metrics['test']['mae']:.4f}
                R²: {metrics['test']['r2']:.4f}
            """)


if __name__ == "__main__":
    main()
