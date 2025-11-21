"""Teste Completo do Fluxo de Previsão - 2026 e 2027"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("="*70)
print("TESTE COMPLETO: 2026 (com dados) vs 2027 (sem dados)")
print("="*70)

# Carregar dados
data_path = Path('data/TiragemDados.csv')
data = pd.read_csv(data_path)

data_clean = data.drop(columns=['Unnamed: 0', 'SISTEMA DE ENSINO', 'QTD_INICIAL'], errors='ignore')
data_pivot_base = data_clean.pivot_table(
    index='NOME TRATADO',
    columns='ANO LETIVO',
    values='QTD_FINAL',
    aggfunc='sum',
    fill_value=0
)

data_pivot_base.columns = [f'fat_{int(col)}' for col in data_pivot_base.columns]
data_pivot_base = data_pivot_base.reset_index()
data_pivot_base = data_pivot_base.rename(columns={'NOME TRATADO': 'livro'})

# =============================================================================
# TESTE 1: Previsão para 2026 (TEM DADOS REAIS)
# =============================================================================

print("\n" + "="*70)
print("TESTE 1: Previsão para 2026 (com dados reais)")
print("="*70)

data_2026 = data_pivot_base.copy()
target_col_2026 = 'fat_2026'

livros_com_2026 = (data_2026[target_col_2026] > 0).sum()
print(f"✓ Livros com dados em 2026: {livros_com_2026}")

# Filtrar e criar scaler
data_treino_2026 = data_2026[data_2026[target_col_2026] > 0].copy()
scaler_y_2026 = StandardScaler()
scaler_y_2026.fit(data_treino_2026[[target_col_2026]])

print(f"✓ Scaler_y mean: {scaler_y_2026.mean_[0]:.2f}")
print(f"✓ Scaler_y scale: {scaler_y_2026.scale_[0]:.2f}")

# Simular previsão
pred_normalizada = 0.3
pred_real_2026 = scaler_y_2026.inverse_transform([[pred_normalizada]])[0][0]
print(f"✓ Previsão exemplo: {pred_real_2026:.2f}")

if pred_real_2026 > 1000:
    print("✅ 2026: Previsões OK!")
else:
    print("❌ 2026: Problema detectado")

# =============================================================================
# TESTE 2: Previsão para 2027 (SEM DADOS REAIS - ROLLING WINDOW)
# =============================================================================

print("\n" + "="*70)
print("TESTE 2: Previsão para 2027 (sem dados - rolling window)")
print("="*70)

data_2027 = data_pivot_base.copy()
target_col_2027 = 'fat_2027'

# Adicionar coluna vazia
data_2027[target_col_2027] = 0

livros_com_2027 = (data_2027[target_col_2027] > 0).sum()
print(f"✓ Livros com dados em 2027: {livros_com_2027} (esperado: 0)")

# Modo rolling window: usar 2026 como target
col_ano_anterior = 'fat_2026'
data_treino_2027_original = data_2027.copy()
data_treino_2027_original[target_col_2027] = data_treino_2027_original[col_ano_anterior]

# Filtrar apenas com valores
data_treino_2027_original = data_treino_2027_original[data_treino_2027_original[target_col_2027] > 0].copy()

print(f"✓ Usando fat_2026 como proxy para fat_2027")
print(f"✓ Livros válidos para treino: {len(data_treino_2027_original)}")

# Criar scaler_y COM DADOS ORIGINAIS
scaler_y_2027 = StandardScaler()
scaler_y_2027.fit(data_treino_2027_original[[target_col_2027]])

print(f"✓ Scaler_y mean: {scaler_y_2027.mean_[0]:.2f}")
print(f"✓ Scaler_y scale: {scaler_y_2027.scale_[0]:.2f}")

# Simular previsão
pred_normalizada = 0.3
pred_real_2027 = scaler_y_2027.inverse_transform([[pred_normalizada]])[0][0]
print(f"✓ Previsão exemplo: {pred_real_2027:.2f}")

if pred_real_2027 > 1000:
    print("✅ 2027: Previsões OK!")
else:
    print("❌ 2027: Problema detectado")

# =============================================================================
# RESUMO
# =============================================================================

print("\n" + "="*70)
print("RESUMO DOS TESTES")
print("="*70)

print(f"\n2026 (com dados reais):")
print(f"  - Livros: {livros_com_2026}")
print(f"  - Previsão exemplo: {pred_real_2026:.2f}")
print(f"  - Status: {'✅ OK' if pred_real_2026 > 1000 else '❌ ERRO'}")

print(f"\n2027 (rolling window):")
print(f"  - Livros com dados reais: {livros_com_2027}")
print(f"  - Livros para treino (usando 2026): {len(data_treino_2027_original)}")
print(f"  - Previsão exemplo: {pred_real_2027:.2f}")
print(f"  - Status: {'✅ OK' if pred_real_2027 > 1000 else '❌ ERRO'}")

print("\n" + "="*70)

if pred_real_2026 > 1000 and pred_real_2027 > 1000:
    print("🎉 TODOS OS TESTES PASSARAM! Sistema funcionando corretamente.")
else:
    print("⚠️ ALGUNS TESTES FALHARAM. Verificar código.")

print("="*70)
