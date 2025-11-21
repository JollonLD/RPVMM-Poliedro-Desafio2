"""Teste do Sistema de Previsão - Validação para 2027"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_prepare_data(target_year):
    """Carrega e prepara dados seguindo a mesma lógica do app"""
    
    # 1. Carregar dados
    data_path = Path('data/TiragemDados.csv')
    data = pd.read_csv(data_path)
    
    # 2. Limpar e pivotar
    data_clean = data.drop(columns=['Unnamed: 0', 'SISTEMA DE ENSINO', 'QTD_INICIAL'], errors='ignore')
    data_pivot = data_clean.pivot_table(
        index='NOME TRATADO',
        columns='ANO LETIVO',
        values='QTD_FINAL',
        aggfunc='sum',
        fill_value=0
    )
    
    data_pivot.columns = [f'fat_{int(col)}' for col in data_pivot.columns]
    data_pivot = data_pivot.reset_index()
    data_pivot = data_pivot.rename(columns={'NOME TRATADO': 'livro'})
    
    # 3. Adicionar target_col se não existe
    target_col = f'fat_{target_year}'
    if target_col not in data_pivot.columns:
        print(f"Adicionando coluna {target_col} (vazia)")
        data_pivot[target_col] = 0
    
    # 4. Calcular quartis
    colunas_fat = [col for col in data_pivot.columns if col.startswith('fat_')]
    anos_anteriores = [col for col in colunas_fat if int(col.replace('fat_', '')) < target_year]
    
    data_pivot['Q1'] = data_pivot[anos_anteriores].apply(lambda row: row.quantile(0.25), axis=1)
    data_pivot['Q2'] = data_pivot[anos_anteriores].apply(lambda row: row.quantile(0.50), axis=1)
    data_pivot['Q3'] = data_pivot[anos_anteriores].apply(lambda row: row.quantile(0.75), axis=1)
    
    return data_pivot, target_col

def encode_and_prepare(data_pivot, target_year, target_col):
    """Encoding e normalização com lógica corrigida"""
    
    data_pivot_encoded = data_pivot.copy()
    data_pivot_original = data_pivot.copy()  # MANTER DADOS ORIGINAIS
    
    # Verificar se target tem valores
    livros_com_target = (data_pivot_encoded[target_col] > 0).sum()
    total_livros = len(data_pivot_encoded)
    
    print(f"\n=== ANÁLISE DO TARGET ({target_year}) ===")
    print(f"Total de livros: {total_livros}")
    print(f"Livros com {target_col} > 0: {livros_com_target}")
    
    if livros_com_target == 0:
        # Caso 2027: usar ano anterior
        ano_anterior = target_year - 1
        col_ano_anterior = f'fat_{ano_anterior}'
        
        print(f"\n⚠️ MODO ROLLING WINDOW: Usando {col_ano_anterior} como target de treino")
        
        # Criar dataset de treino com ano anterior como target (DADOS ORIGINAIS)
        data_for_training_original = data_pivot_original.copy()
        data_for_training_original[target_col] = data_for_training_original[col_ano_anterior]
        
        # Filtrar apenas livros com valores
        data_for_training_original = data_for_training_original[data_for_training_original[target_col] > 0].copy()
        print(f"Livros válidos para treino: {len(data_for_training_original)}")
    else:
        # Caso normal
        data_for_training_original = data_pivot_original[data_pivot_original[target_col] > 0].copy()
        print(f"Usando dados reais de {target_year}")
    
    # Label Encoding
    label_encoder = LabelEncoder()
    data_pivot_encoded['livro_encoded'] = label_encoder.fit_transform(data_pivot_encoded['livro'])
    
    data_for_training = data_for_training_original.copy()
    data_for_training['livro_encoded'] = label_encoder.transform(data_for_training['livro'])
    
    # CRIAR SCALER_Y COM DADOS ORIGINAIS (NÃO NORMALIZADOS)
    scaler_y = StandardScaler()
    scaler_y.fit(data_for_training_original[[target_col]])
    
    print(f"\n=== SCALER_Y (COM DADOS ORIGINAIS) ===")
    print(f"Mean: {scaler_y.mean_[0]:.2f}")
    print(f"Scale: {scaler_y.scale_[0]:.2f}")
    
    # Normalização
    colunas_numericas = [col for col in data_for_training.columns 
                         if col not in ['livro', 'livro_encoded']]
    
    scaler = StandardScaler()
    data_for_training[colunas_numericas] = scaler.fit_transform(data_for_training[colunas_numericas])
    
    X = data_for_training.drop(columns=['livro', target_col])
    y = data_for_training[target_col]
    
    return X, y, scaler_y

# ============================================================================
# TESTE PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("TESTE DE PREVISÃO PARA 2027")
    print("="*70)
    
    # Teste para 2027
    data_pivot, target_col = load_and_prepare_data(2027)
    X, y, scaler_y = encode_and_prepare(data_pivot, 2027, target_col)
    
    print(f"\n=== RESULTADO ===")
    print(f"Features (X): {X.shape}")
    print(f"Target (y): {y.shape}")
    print(f"Target mean: {y.mean():.4f}")
    print(f"Target std: {y.std():.4f}")
    
    # Simular previsão
    print(f"\n=== SIMULAÇÃO DE PREVISÃO ===")
    pred_normalizada = 0.5  # Exemplo de previsão do modelo
    pred_real = scaler_y.inverse_transform([[pred_normalizada]])[0][0]
    
    print(f"Previsão normalizada: {pred_normalizada}")
    print(f"Previsão desnormalizada: {pred_real:.2f}")
    
    if pred_real > 100:
        print("\n✅ SUCESSO! Previsões serão realistas (não zeros)")
    else:
        print("\n❌ ERRO! Previsões ainda dão valores muito baixos")
    
    print("\n" + "="*70)
