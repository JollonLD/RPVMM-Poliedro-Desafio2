"""Interface Streamlit para Previsão de Tiragem de Livros
-------------------------------------------------------
Sistema dinâmico que permite:
- Seleção de ano-alvo (2025, 2026, etc.)
- Upload de novos dados históricos
- Retreinamento automático de modelos
- Previsões com buffer de segurança (Regressão Quantílica)

Autor: Sistema de ML para Previsão de Tiragem
Data: 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Imports condicionais para modelos
try:
    from lightgbm import LGBMRegressor
    LGBM_AVAILABLE = True                                    
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    LGBM_AVAILABLE = False
    st.warning("⚠️ LightGBM não instalado. Usando GradientBoosting (mais lento). Instale com: pip install lightgbm")


# ============================================================================
# FUNÇÕES DE BACKEND
# ============================================================================

@st.cache_data
def load_data(base_file, new_file=None):
    """
    Carrega dados base e opcionalmente concatena novos dados.
    
    Args:
        base_file: Arquivo CSV/Excel com dados base (comp_agg) OU caminho string
        new_file: Arquivo CSV/Excel opcional com dados novos (ex: 2025 real)
    
    Returns:
        DataFrame combinado
    """
    # Carregar dados base (aceita tanto file object quanto string path)
    if isinstance(base_file, str):
        # É um caminho de arquivo
        if base_file.endswith('.csv'):
            df_base = pd.read_csv(base_file)
        else:  # Excel
            df_base = pd.read_excel(base_file)
    else:
        # É um file object (upload)
        if base_file.name.endswith('.csv'):
            df_base = pd.read_csv(base_file)
        else:  # Excel
            df_base = pd.read_excel(base_file)
    
    st.success(f"✓ Dados base carregados: {len(df_base)} registros")
    
    # Se há arquivo novo, concatenar
    if new_file is not None:
        if new_file.name.endswith('.csv'):
            df_new = pd.read_csv(new_file)
        else:
            df_new = pd.read_excel(new_file)
        
        df_combined = pd.concat([df_base, df_new], ignore_index=True)
        st.success(f"✓ Novos dados adicionados: +{len(df_new)} registros. Total: {len(df_combined)}")
        return df_combined
    
    return df_base


def prepare_features_and_target(df, target_year):
    """
    Prepara features e target dinamicamente baseado no ano-alvo.
    
    ESTRATÉGIA CORRETA PARA PREVISÃO:
    - Sempre treina com o ÚLTIMO ANO DISPONÍVEL que tem dados
    - Prevê o ANO-ALVO (que pode não ter dados)
    - Exemplo: Para prever 2026, treina com 2025 (usando 2022-2024 como features)
    
    Args:
        df: DataFrame com dados (COLECAO, NOME_TRATADO, MOMENTO, anos históricos)
        target_year: Ano a ser previsto (ex: 2025, 2026)
    
    Returns:
        X, y, feature_names, encoders_dict, year_for_training, years_for_prediction
    """
    df = df.copy()
    
    # 1. ENCODING DE VARIÁVEIS CATEGÓRICAS
    encoder_colecao = LabelEncoder()
    encoder_livro = LabelEncoder()
    encoder_momento = LabelEncoder()
    
    df['colecao_enc'] = encoder_colecao.fit_transform(df['COLECAO'].astype(str))
    df['nome_tratado_enc'] = encoder_livro.fit_transform(df['NOME_TRATADO'].astype(str))
    df['momento_enc'] = encoder_momento.fit_transform(df['MOMENTO'].astype(str))
    
    # Salvar encoders para uso posterior
    encoders_dict = {
        'colecao': encoder_colecao,
        'livro': encoder_livro,
        'momento': encoder_momento
    }
    
    # 2. FEATURES ESTÁTICAS BÁSICAS (não mudam com o ano)
    feature_cols_static_basic = [
        'colecao_enc', 
        'nome_tratado_enc', 
        'momento_enc',
        'n_registros', 
        'meses_por_momento'
    ]
    
    # 3. IDENTIFICAR TODAS AS COLUNAS DE ANO DISPONÍVEIS
    all_columns = df.columns.tolist()
    year_columns = []
    for col in all_columns:
        try:
            year_val = int(col)
            if 2000 <= year_val <= 2100:
                year_columns.append(col)
        except (ValueError, TypeError):
            continue
    
    year_columns = sorted(year_columns)
    
    if not year_columns:
        st.error("❌ Erro: Nenhuma coluna de ano encontrada no dataset")
        st.stop()
    
    # 4. ENCONTRAR O ÚLTIMO ANO COM DADOS REAIS PARA USAR COMO TARGET DE TREINO
    year_for_training = None
    for year in reversed(year_columns):
        if df[year].sum() > 0:
            year_for_training = int(year)
            break
    
    if year_for_training is None:
        st.error("❌ Erro: Nenhum ano no dataset tem dados válidos (todos zerados)")
        st.stop()
    
    # 5. DETERMINAR FEATURES DE LAG BASEADO NO TARGET_YEAR (não no year_for_training!)
    # Isso garante que o modelo treine com a MESMA quantidade de features que usará na previsão
    
    # TODOS os anos antes do target_year
    anos_disponiveis_antes_target = [int(year) for year in year_columns if int(year) < target_year]
    
    if not anos_disponiveis_antes_target:
        st.error(f"❌ Erro: Nenhum histórico disponível para prever {target_year}")
        st.stop()
    
    anos_lag_features = sorted(anos_disponiveis_antes_target)  # TODOS os anos disponíveis
    feature_cols_lag = [str(ano) for ano in anos_lag_features]
    
    st.sidebar.write(f"**Anos usados como features**: {feature_cols_lag}")
    st.sidebar.write(f"**Treino**: {feature_cols_lag} → {year_for_training}")
    st.sidebar.write(f"**Previsão**: {feature_cols_lag} → {target_year}")
    
    # 6. ADICIONAR FEATURE DE CONTRATO DINÂMICA
    # Criar coluna de contrato para o ano de treino
    contrato_col_name = f'contrato_{year_for_training}'
    
    if contrato_col_name in df.columns:
        st.sidebar.write(f"✅ Usando contrato específico: {contrato_col_name}")
        # Criar cópia da coluna de contrato do ano de treino
        df['contrato_atual'] = df[contrato_col_name].fillna(0)
    elif 'contrato_per_momento' in df.columns:
        st.sidebar.write(f"⚠️ Usando contrato médio (fallback)")
        df['contrato_atual'] = df['contrato_per_momento'].fillna(0)
    else:
        st.sidebar.write(f"⚠️ Sem dados de contrato")
        df['contrato_atual'] = 0
    
    # 7. PREPARAR NOMES DE FEATURES (features básicas + contrato dinâmico + anos de lag)
    feature_cols_static = feature_cols_static_basic + ['contrato_atual']
    feature_names = feature_cols_static + feature_cols_lag
    
    # 8. PREPARAR DADOS DE TREINO
    X = df[feature_names].copy()
    y = df[str(year_for_training)].copy()
    
    # 9. TRATAMENTO DE MISSING VALUES
    X = X.fillna(0).astype(float)
    y = y.fillna(0).astype(float)
    
    # 10. INFORMAÇÕES DE DEBUG
    if target_year == year_for_training:
        st.info(f"""
        **🎯 Previsão para {target_year} (ano com dados reais):**
        - 📊 Target de treino: **{year_for_training}**
        - 📈 Features lag: **{', '.join(feature_cols_lag)}**
        - 📦 Total de features: {len(feature_names)}
        - 📝 Registros válidos (y > 0): {(y > 0).sum()}
        """)
    else:
        st.info(f"""
        **🎯 Previsão para {target_year} (ano futuro SEM dados):**
        - 📊 Treinando com ano: **{year_for_training}** (último ano com dados)
        - 📈 Features lag: **{', '.join(feature_cols_lag)}**
        - 🔮 Target treino: {year_for_training} | Target previsão: {target_year}
        - 📦 Total de features: {len(feature_names)}
        - 📝 Registros válidos (y > 0): {(y > 0).sum()}
        
        **💡 Estratégia**: Modelo aprende padrão usando {year_for_training}, 
        depois aplica para prever {target_year} com as mesmas features.
        """)
    
    return X, y, feature_names, feature_names, encoders_dict, year_for_training, feature_cols_lag
    
    # 7. PREPARAR DADOS DE TREINO
    feature_names_training = feature_cols_static + feature_cols_lag_training
    X = df[feature_names_training].copy()
    y = df[str(year_for_training)].copy()
    
    # 8. PREPARAR NOMES DE FEATURES PARA PREVISÃO (quando for prever target_year)
    feature_names_prediction = feature_cols_static + feature_cols_lag_prediction
    
    # 9. TRATAMENTO DE MISSING VALUES
    X = X.fillna(0).astype(float)
    y = y.fillna(0).astype(float)
    
    # 10. INFORMAÇÕES DE DEBUG
    if target_year == year_for_training:
        st.info(f"""
        **🎯 Previsão para {target_year} (ano com dados reais):**
        - 📊 Target de treino: **{year_for_training}**
        - 📈 Features para treino: **{', '.join(feature_cols_lag_training)}**
        - � Features para previsão: **{', '.join(feature_cols_lag_prediction)}**
        - 📦 Total de features: {len(feature_names_training)}
        - 📝 Registros válidos (y > 0): {(y > 0).sum()}
        """)
    else:
        st.info(f"""
        **🎯 Previsão para {target_year} (ano futuro):**
        - 📊 Treinando com ano: **{year_for_training}** (último ano com dados)
        - � Features para treino: **{', '.join(feature_cols_lag_training)}** → {year_for_training}
        - 🔮 Features para previsão: **{', '.join(feature_cols_lag_prediction)}** → {target_year}
        - 📦 Total de features: {len(feature_names_training)}
        - 📝 Registros válidos (y > 0): {(y > 0).sum()}
        
        **💡 Estratégia**: Modelo aprende a prever {year_for_training} usando {len(feature_cols_lag_training)} anos de histórico,
        depois aplica esse conhecimento usando {len(feature_cols_lag_prediction)} anos para prever {target_year}.
        """)
    
    return X, y, feature_names_training, feature_names_prediction, encoders_dict, year_for_training, feature_cols_lag_prediction


@st.cache_resource
def train_models(X, y, target_year, year_for_training):
    """
    Treina dois modelos:
    1. Modelo de Média: Prevê o valor mais provável (MSE)
    2. Modelo de Segurança: Prevê o percentil 75 (buffer para evitar ruptura)
    
    Args:
        X: Features (anos históricos + estáticas)
        y: Target (ano usado para treino)
        target_year: Ano que queremos prever
        year_for_training: Ano real usado como target no treino
    
    Returns:
        dict com modelos treinados e metadados
    """
    with st.spinner(f'🔄 Treinando modelos (treino: {year_for_training}, previsão: {target_year})...'):
        
        # Remover registros com target zerado (dados inválidos)
        mask_valid = y > 0
        X_train = X[mask_valid]
        y_train = y[mask_valid]
        
        if len(X_train) == 0:
            st.error(f"❌ Erro: Todos os registros do ano {year_for_training} estão zerados")
            st.info("Verifique se o dataset contém dados válidos.")
            st.stop()
        
        st.success(f"✅ Dados de treino: {len(X_train)} registros válidos (removidos {len(X) - len(X_train)} com y=0)")
        
        # MODELO 1: MÉDIA (Previsão mais provável)
        if LGBM_AVAILABLE:
            modelo_media = LGBMRegressor(
                objective='regression',
                n_estimators=300,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                verbose=-1
            )
        else:
            modelo_media = GradientBoostingRegressor(
                loss='squared_error',
                n_estimators=300,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        
        # Pipeline com scaler
        pipeline_media = Pipeline([
            ('scaler', StandardScaler()),
            ('model', modelo_media)
        ])
        pipeline_media.fit(X_train, y_train)
        
        # MODELO 2: SEGURANÇA (Percentil 75 - Buffer para cima)
        if LGBM_AVAILABLE:
            modelo_seguranca = LGBMRegressor(
                objective='quantile',
                alpha=0.75,  # Percentil 75
                n_estimators=300,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                verbose=-1
            )
        else:
            modelo_seguranca = GradientBoostingRegressor(
                loss='quantile',
                alpha=0.75,  # Percentil 75
                n_estimators=300,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        
        # Pipeline com scaler
        pipeline_seguranca = Pipeline([
            ('scaler', StandardScaler()),
            ('model', modelo_seguranca)
        ])
        pipeline_seguranca.fit(X_train, y_train)
        
        # Calcular métricas no conjunto de treino (para validação)
        from sklearn.metrics import mean_absolute_error, r2_score
        
        pred_media_train = pipeline_media.predict(X_train)
        mae_media = mean_absolute_error(y_train, pred_media_train)
        r2_media = r2_score(y_train, pred_media_train)
        
        pred_seg_train = pipeline_seguranca.predict(X_train)
        mae_seg = mean_absolute_error(y_train, pred_seg_train)
        erro_medio_seg = (pred_seg_train - y_train).mean()
        
        st.success(f"""
        ✅ **Modelos treinados com sucesso!**
        
        **Modelo Média (mais acurado):**
        - MAE: {mae_media:.2f}
        - R²: {r2_media:.3f}
        
        **Modelo Segurança (buffer conservador):**
        - MAE: {mae_seg:.2f}
        - Erro Médio: {erro_medio_seg:+.2f} ({"positivo = buffer de segurança" if erro_medio_seg > 0 else "verificar"})
        """)
        
    # Retornar features corretas (as que foram realmente usadas no treino)
    # Nota: salvamos feature_names_train (usado no treino) e feature_names_pred (para previsão)
    # Como estamos no escopo da função, precisamos receber isso como parâmetro
    
    return {
        'media': pipeline_media,
        'seguranca': pipeline_seguranca,
        'target_year': target_year,
        'year_for_training': year_for_training,
        'metrics': {
            'mae_media': mae_media,
            'r2_media': r2_media,
            'mae_seguranca': mae_seg,
            'erro_medio_seguranca': erro_medio_seg
        }
    }


def make_prediction(df, models_dict, encoders, inputs, target_year):
    """
    Faz previsão para uma combinação específica de Coleção/Livro/Momento.
    
    Args:
        df: DataFrame completo
        models_dict: Dicionário com modelos treinados
        encoders: Dicionário com LabelEncoders
        inputs: dict com {'Coleção': ..., 'Livro': ..., 'Momento': ...}
        target_year: Ano-alvo
    
    Returns:
        pred_media, pred_seguranca, info_dict (com histórico)
    """
    # 1. LOCALIZAR A LINHA CORRESPONDENTE AOS INPUTS
    mask = (
        (df['COLECAO'] == inputs['Coleção']) & 
        (df['NOME_TRATADO'] == inputs['Livro']) & 
        (df['MOMENTO'] == inputs['Momento'])
    )
    
    if mask.sum() == 0:
        st.error("❌ Combinação não encontrada no dataset!")
        return None, None, None
    
    row = df[mask].iloc[0]
    
    # 2. PREPARAR FEATURES CATEGÓRICAS (ENCODADAS)
    try:
        colecao_enc = encoders['colecao'].transform([inputs['Coleção']])[0]
        livro_enc = encoders['livro'].transform([inputs['Livro']])[0]
        momento_enc = encoders['momento'].transform([inputs['Momento']])[0]
    except ValueError as e:
        st.error(f"❌ Erro ao codificar inputs: {e}")
        st.info("Verifique se a combinação selecionada está presente no dataset usado para treino.")
        return None, None, None
    
    # 3. FEATURES ESTÁTICAS
    n_registros = row['n_registros']
    meses_por_momento = row['meses_por_momento']
    
    # 3b. FEATURE DE CONTRATO DINÂMICA
    # Usar contrato do ano de previsão se disponível
    contrato_col_name = f'contrato_{target_year}'
    if contrato_col_name in row.index and pd.notna(row[contrato_col_name]):
        contrato_atual = row[contrato_col_name]
    elif 'contrato_per_momento' in row.index:
        contrato_atual = row['contrato_per_momento']
    else:
        contrato_atual = 0
    
    # 4. FEATURES DE LAG (DINÂMICAS) - Usar feature_cols_lag do models_dict
    # Esses são TODOS os anos anteriores ao target_year
    feature_cols_lag = models_dict.get('feature_cols_lag', [])
    
    if not feature_cols_lag:
        # Fallback para compatibilidade com versões antigas
        feature_names_pred = models_dict.get('feature_names_pred', models_dict.get('features', []))
        static_features = ['colecao_enc', 'nome_tratado_enc', 'momento_enc', 'n_registros', 'meses_por_momento', 'contrato_atual']
        feature_cols_lag = [f for f in feature_names_pred if f not in static_features]
    
    # Extrair valores de lag do DataFrame
    lag_values = [row[year_col] if year_col in row.index else 0 for year_col in feature_cols_lag]
    
    # 5. MONTAR VETOR DE FEATURES NA ORDEM CORRETA
    # Ordem: [features estáticas] + [contrato dinâmico] + [todos os anos de lag na ordem usada no treino]
    feature_vector = np.array([[
        colecao_enc,
        livro_enc,
        momento_enc,
        n_registros,
        meses_por_momento,
        contrato_atual,  # Feature dinâmica de contrato
        *lag_values  # Expande todos os valores de lag dinamicamente
    ]])
    
    # 6. FAZER PREDIÇÕES
    pred_media = models_dict['media'].predict(feature_vector)[0]
    pred_seguranca = models_dict['seguranca'].predict(feature_vector)[0]
    
    # 7. INFORMAÇÕES ADICIONAIS PARA EXIBIR
    # Criar dicionário de histórico com TODOS os anos de lag
    historico_dict = {}
    for year_col, value in zip(feature_cols_lag, lag_values):
        historico_dict[year_col] = value
    
    info_dict = {
        'historico': historico_dict,
        'contrato': contrato_atual,  # Contrato do ano específico
        'n_registros': n_registros,
        'buffer': pred_seguranca - pred_media,
        'buffer_pct': ((pred_seguranca - pred_media) / pred_media * 100) if pred_media > 0 else 0
    }
    
    return pred_media, pred_seguranca, info_dict


# ============================================================================
# INTERFACE STREAMLIT
# ============================================================================

def main():
    # CONFIGURAÇÃO DA PÁGINA
    st.set_page_config(
        page_title="Modelo Previsão de Tiragem",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # ========================================================================
    # HEADER PRINCIPAL
    # ========================================================================
    st.title("📚 Modelo Previsão de Tiragem")
    st.markdown("Sistema inteligente para previsão de tiragem com dois modelos: **Média** (acurado) e **Segurança** (buffer P75)")
    
    # Controles no header
    col1, col2, col3, col4 = st.columns([2, 2, 2, 2])
    
    with col1:
        # Botão para gerar dados base automaticamente
        if st.button("🔄 Gerar Dados Base", help="Processa os CSVs originais e gera dados_base.csv"):
            with st.spinner("Gerando dados base..."):
                import subprocess
                result = subprocess.run(
                    ["python", "scripts/export_comp_agg.py"],
                    capture_output=True,
                    text=True,
                    cwd="/home/pierrot/Documents/RPVMM-Poliedro-Desafio2"
                )
                if result.returncode == 0:
                    st.success("✅ Dados base gerados com sucesso!")
                    # Limpar cache para recarregar dados
                    st.cache_data.clear()
                    st.rerun()
                else:
                    st.error(f"❌ Erro ao gerar dados: {result.stderr}")
    
    with col2:
        # Seleção do ano-alvo
        current_year = 2025
        target_year = st.selectbox(
            "🎯 Ano-alvo",
            options=[current_year, current_year + 1, current_year + 2],
            help="Ano para fazer a previsão"
        )
    
    with col3:
        # Upload opcional de novos dados
        new_file = st.file_uploader(
            "📁 Novos Dados (Opcional)",
            type=["csv", "xlsx"],
            help="Adicione dados novos (ex: 2025 real para prever 2026)"
        )
    
    with col4:
        # Status do modelo
        if 'models_dict' in st.session_state and 'target_year' in st.session_state:
            if st.session_state['target_year'] == target_year:
                st.success(f"✅ Modelo: {target_year}")
            else:
                st.warning(f"⚠️ Retreinar p/ {target_year}")
        else:
            st.info("ℹ️ Modelo não treinado")
    
    st.markdown("---")
    
    # ========================================================================
    # AUTO-CARREGAR DADOS BASE
    # ========================================================================
    base_path = "/home/pierrot/Documents/RPVMM-Poliedro-Desafio2/models/dados_base.csv"
    
    # Verificar se dados_base.csv existe
    import os
    if not os.path.exists(base_path):
        st.error("❌ Arquivo dados_base.csv não encontrado!")
        st.info("👉 Clique em '🔄 Gerar Dados Base' para criar o arquivo")
        st.stop()
    
    # Carregar dados base automaticamente
    try:
        df = load_data(base_path, new_file)
    except Exception as e:
        st.error(f"❌ Erro ao carregar dados: {e}")
        st.stop()
    
    # ========================================================================
    # AUTO-TREINAR QUANDO NECESSÁRIO
    # ========================================================================
    need_training = False
    
    # Verificar se precisa treinar
    if 'models_dict' not in st.session_state:
        need_training = True
        reason = "Modelo não treinado"
    elif 'target_year' not in st.session_state or st.session_state['target_year'] != target_year:
        need_training = True
        reason = f"Ano alterado para {target_year}"
        # Limpar cache quando mudar de ano
        st.cache_resource.clear()
    elif 'df' not in st.session_state or len(st.session_state['df']) != len(df):
        need_training = True
        reason = "Novos dados adicionados"
        st.cache_resource.clear()
    
    # Auto-treinar se necessário
    if need_training:
        with st.spinner(f"🔄 Treinando modelos... ({reason})"):
            try:
                # Preparar features e target
                X, y, feature_names_train, feature_names_pred, encoders, year_for_training, feature_cols_lag = prepare_features_and_target(df, target_year)
                
                # Salvar no session_state
                st.session_state['df'] = df
                st.session_state['X'] = X
                st.session_state['y'] = y
                st.session_state['feature_names'] = feature_names_train
                st.session_state['encoders'] = encoders
                st.session_state['target_year'] = target_year
                st.session_state['year_for_training'] = year_for_training
                st.session_state['feature_cols_lag'] = feature_cols_lag
                
                # Treinar modelos
                models_dict = train_models(X, y, target_year, year_for_training)
                models_dict['feature_names_train'] = feature_names_train
                models_dict['feature_names_pred'] = feature_names_pred
                models_dict['feature_cols_lag'] = feature_cols_lag
                st.session_state['models_dict'] = models_dict
                
                st.success(f"✅ Modelos treinados para {target_year}!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Erro no treino: {e}")
                st.stop()
    
    # Recuperar do session_state
    models_dict = st.session_state['models_dict']
    encoders = st.session_state['encoders']
    
    st.markdown("---")
    
    # ========================================================================
    # PAINEL PRINCIPAL - PREVISÃO
    # ========================================================================
    
    st.header("🎯 Fazer Previsão")
    
    # Criar três colunas para os filtros
    col1, col2, col3 = st.columns(3)
    
    # FILTROS EM CASCATA
    with col1:
        colecao = st.selectbox(
            "📚 Coleção:",
            options=sorted(df['COLECAO'].unique()),
            help="Selecione a coleção do livro"
        )
    
    with col2:
        livros_disponiveis = df[df['COLECAO'] == colecao]['NOME_TRATADO'].unique()
        livro = st.selectbox(
            "📖 Livro:",
            options=sorted(livros_disponiveis),
            help="Selecione o livro específico"
        )
    
    with col3:
        momentos_disponiveis = df[
            (df['COLECAO'] == colecao) & 
            (df['NOME_TRATADO'] == livro)
        ]['MOMENTO'].unique()
        momento = st.selectbox(
            "📅 Momento:",
            options=sorted(momentos_disponiveis),
            help="Selecione o momento de entrega"
        )
    
    st.markdown("---")
    
    # BOTÃO DE PREVISÃO
    if st.button("🎯 Calcular Previsão", type="primary"):
        inputs = {
            'Coleção': colecao,
            'Livro': livro,
            'Momento': momento
        }
        
        # Fazer previsão
        pred_media, pred_seguranca, info = make_prediction(
            df, models_dict, encoders, inputs, target_year
        )
        
        if pred_media is not None:
            # EXIBIR RESULTADOS
            st.success(f"✅ Previsão calculada para **{target_year}**")
            
            # Métricas principais
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    label=f"📊 Previsão Mais Provável ({target_year})",
                    value=f"{pred_media:,.0f}",
                    help="Modelo de Média: Previsão mais acurada"
                )
            
            with col2:
                st.metric(
                    label=f"🛡️ Previsão de Segurança ({target_year})",
                    value=f"{pred_seguranca:,.0f}",
                    delta=f"+{info['buffer']:.0f} ({info['buffer_pct']:.1f}%)",
                    help="Percentil 75: Buffer para evitar falta de material"
                )
            
            with col3:
                st.metric(
                    label="📦 Contrato por Momento",
                    value=f"{info['contrato']:,.0f}",
                    help="Quantidade contratada para este momento"
                )
            
            # HISTÓRICO E ANÁLISE
            st.markdown("---")
            st.subheader("📈 Análise Detalhada")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📊 Histórico de Tiragem**")
                hist_df = pd.DataFrame({
                    'Ano': list(info['historico'].keys()),
                    'Tiragem': list(info['historico'].values())
                })
                st.dataframe(hist_df, hide_index=True, width='stretch')
                
                # Calcular tendência
                valores = list(info['historico'].values())
                if len(valores) >= 2 and valores[-2] > 0:
                    crescimento = ((valores[-1] - valores[-2]) / valores[-2]) * 100
                    st.info(f"📈 Crescimento recente: **{crescimento:+.1f}%**")
            
            with col2:
                st.markdown("**🎯 Recomendações**")
                
                # Comparar com contrato
                if info['contrato'] > 0:
                    aderencia_media = (pred_media / info['contrato']) * 100
                    aderencia_seg = (pred_seguranca / info['contrato']) * 100
                    
                    st.write(f"**Aderência ao Contrato:**")
                    st.write(f"- Previsão Média: {aderencia_media:.1f}%")
                    st.write(f"- Previsão Segurança: {aderencia_seg:.1f}%")
                    
                    if aderencia_seg > 110:
                        st.warning("⚠️ Previsão de segurança excede contrato em >10%")
                    elif aderencia_media < 90:
                        st.info("💡 Previsão abaixo do contrato - considerar renegociação")
                else:
                    st.warning("⚠️ Sem contrato mapeado para este item")
                
                st.write(f"\n**Buffer de Segurança:** +{info['buffer']:.0f} unidades")
                st.write(f"**Percentual de Buffer:** {info['buffer_pct']:.1f}%")
                
                if info['buffer_pct'] > 20:
                    st.info("💡 Buffer alto - adequado para itens críticos")
                elif info['buffer_pct'] < 10:
                    st.warning("⚠️ Buffer baixo - considere usar previsão de segurança")
    
    # ========================================================================
    # RODAPÉ COM INFORMAÇÕES
    # ========================================================================
    st.markdown("---")
    with st.expander("ℹ️ Sobre os Modelos"):
        st.markdown(f"""
        ### Modelos Treinados
        
        **1. Modelo de Média (RandomForest/LGBM)**
        - Objetivo: Minimizar erro absoluto (MAE)
        - Uso: Previsão mais acurada para análises e planejamento geral
        - MAE: {models_dict['metrics']['mae_media']:.2f}
        - R²: {models_dict['metrics']['r2_media']:.3f}
        
        **2. Modelo de Segurança (Regressão Quantílica Q75)**
        - Objetivo: Prever percentil 75 (buffer de segurança)
        - Uso: Evitar ruptura de estoque - previsão conservadora
        - MAE: {models_dict['metrics']['mae_seguranca']:.2f}
        - Buffer médio: {models_dict['metrics']['erro_medio_seguranca']:+.2f}
        
        ### Features Utilizadas
        - **Estáticas**: Coleção, Livro, Momento, N° Registros, Meses/Momento, Contrato/Momento
        - **Históricas (Lag)**: TODOS os anos anteriores ao ano-alvo disponíveis no dataset
        - **Total Features**: {len(models_dict.get('feature_names_train', models_dict.get('features', [])))} features
        - **Anos usados**: {', '.join(models_dict.get('feature_cols_lag', []))}
        
        ### Estratégia de Previsão
        **Como funciona:**
        1. O modelo usa TODOS os anos anteriores ao target_year como features
        2. Treina com o último ano que tem dados reais
        3. Prevê o target_year usando as mesmas features
        
        **Exemplo para prever 2026:**
        - Features: [2022, 2023, 2024, 2025] (todos os anos < 2026)
        - Treino: [2022,2023,2024,2025] → 2025 (aprende o padrão)
        - Previsão: [2022,2023,2024,2025] → 2026 (aplica o padrão)
        
        **Vantagem:** Captura TODA a tendência histórica disponível, não apenas últimos 3 anos.
        
        ### Dados de Treino
        {len(st.session_state['X'])} registros
        """)


if __name__ == "__main__":
    main()
