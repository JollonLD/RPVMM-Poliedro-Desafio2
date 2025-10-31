"""
Script para exportar comp_agg do notebook para uso no Streamlit
----------------------------------------------------------------
Este script replica o processamento do notebook e gera o arquivo
dados_base.csv necessário para a interface Streamlit.

Uso:
    python scripts/export_comp_agg.py
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from difflib import SequenceMatcher
import unicodedata

# Paths
BASE = '/home/pierrot/Documents/RPVMM-Poliedro-Desafio2'
COMP_PATH = os.path.join(BASE, 'data', 'Desafio 2 - Tiragem - Base de Dados - Base por Componente.csv')
COLECAO_PATH = os.path.join(BASE, 'data', 'Desafio 2 - Tiragem - Base de Dados - Base por Coleção.csv')
OUTPUT_PATH = os.path.join(BASE, 'models', 'dados_base.csv')

print('='*80)
print('EXPORTAÇÃO DE COMP_AGG PARA STREAMLIT')
print('='*80)

# Funções auxiliares
def normalize_text(s):
    if s is None: return ''
    s = str(s).strip()
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = ' '.join(s.split())
    return s

def fuzzy_best_match(src, candidates):
    if not candidates:
        return None, 0.0
    s_norm = normalize_text(src)
    best = None
    best_score = 0.0
    for p in candidates:
        score = SequenceMatcher(None, s_norm, normalize_text(p)).ratio()
        if score > best_score:
            best_score = score
            best = p
    return best, best_score

# 1. CARREGAR DADOS
print('\n1. Carregando dados...')
comp = pd.read_csv(COMP_PATH, encoding='utf-8')
colecao = pd.read_csv(COLECAO_PATH, encoding='utf-8')

comp.columns = [c.strip() for c in comp.columns]
colecao.columns = [c.strip() for c in colecao.columns]
comp['COLECAO'] = comp['COLECAO'].astype(str).str.strip()
comp['MOMENTO'] = comp['MOMENTO'].astype(str).str.strip()

print(f'   ✓ Componentes: {len(comp)} registros')
print(f'   ✓ Coleções: {len(colecao)} registros')

# 2. CONVERTER ANOS PARA NUMÉRICO
print('\n2. Convertendo colunas de anos...')
years = ['2022', '2023', '2024', '2025']
for y in years:
    if y in comp.columns:
        comp[y] = comp[y].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
        comp[y] = pd.to_numeric(comp[y], errors='coerce').fillna(0.0)
        print(f'   ✓ Ano {y}: média = {comp[y].mean():.2f}')
    else:
        comp[y] = 0.0
        print(f'   ⚠️ Ano {y}: coluna não encontrada, preenchida com zeros')

# 3. PROCESSAR CONTRATOS POR ANO
print('\n3. Processando contratos por ano...')
if 'Nome_Produto' in colecao.columns and 'Quantidade_Total' in colecao.columns and 'Ano' in colecao.columns:
    # Agrupar por Nome_Produto + Ano para ter contratos específicos de cada ano
    contr_por_ano = colecao.groupby(['Nome_Produto', 'Ano'])['Quantidade_Total'].sum().reset_index()
    contr_por_ano = contr_por_ano.rename(columns={'Quantidade_Total': 'contrato_total', 'Ano': 'ano_contrato'})
    print(f'   ✓ Contratos por produto-ano: {len(contr_por_ano)}')
    print(f'   ✓ Anos disponíveis: {sorted(contr_por_ano["ano_contrato"].unique())}')
    
    # Também manter versão agregada (soma de todos os anos) como fallback
    contr_total = colecao.groupby('Nome_Produto')['Quantidade_Total'].sum().reset_index()
    contr_total = contr_total.rename(columns={'Quantidade_Total': 'contrato_total_geral'})
    print(f'   ✓ Contratos totais (todos os anos): {len(contr_total)}')
else:
    contr_por_ano = pd.DataFrame(columns=['Nome_Produto', 'ano_contrato', 'contrato_total'])
    contr_total = pd.DataFrame(columns=['Nome_Produto', 'contrato_total_geral'])
    print('   ⚠️ Colunas de contrato não encontradas')

# 4. AGREGAR POR COLEÇÃO + NOME_TRATADO + MOMENTO
print('\n4. Agregando por coleção + livro + momento...')
group_cols = ['COLECAO', 'NOME_TRATADO', 'MOMENTO']
comp_agg = comp.groupby(group_cols)[['2022', '2023', '2024', '2025']].sum().reset_index()
comp_agg['n_registros'] = comp.groupby(group_cols).size().values

# Calcular número de momentos por coleção
mom_counts = comp.groupby('COLECAO')['MOMENTO'].nunique().reset_index()
mom_counts = mom_counts.rename(columns={'MOMENTO': 'n_moments'})
comp_agg = comp_agg.merge(mom_counts, on='COLECAO', how='left')
comp_agg['n_moments'] = comp_agg['n_moments'].fillna(1).astype(int)

print(f'   ✓ Registros agregados: {len(comp_agg)}')

# 5. FUZZY MATCHING COM CONTRATOS
print('\n5. Mapeando contratos via fuzzy matching...')
produtos = contr_por_ano['Nome_Produto'].dropna().unique().tolist() if not contr_por_ano.empty else []
comp_agg['colecao_key'] = comp_agg['COLECAO'].astype(str).apply(lambda s: s.split(' - ')[0].strip())

# Mapping por NOME_TRATADO
mapping_nt = {}
for nt in comp_agg['NOME_TRATADO'].astype(str).unique():
    best, score = fuzzy_best_match(nt, produtos)
    mapping_nt[nt] = best

comp_agg['mapped_for_merge'] = comp_agg['NOME_TRATADO'].map(mapping_nt)

# Mapping por colecao_key para não mapeados
unmapped_mask = comp_agg['mapped_for_merge'].isna()
mapping_ck = {}
for c in comp_agg.loc[unmapped_mask, 'colecao_key'].unique():
    best, score = fuzzy_best_match(c, produtos)
    mapping_ck[c] = best
comp_agg.loc[unmapped_mask, 'mapped_for_merge'] = comp_agg.loc[unmapped_mask, 'colecao_key'].map(mapping_ck)

# 6. CRIAR COLUNAS DE CONTRATO POR ANO
print('\n6. Criando features de contrato por ano...')

# Inicializar colunas de contrato para cada ano
for year in years:
    comp_agg[f'contrato_{year}'] = 0.0

# Merge com contratos por ano
mapeados = (~comp_agg['mapped_for_merge'].isna()).sum()
print(f'   ✓ Registros mapeados: {mapeados}/{len(comp_agg)}')

# Para cada ano, fazer merge com contratos daquele ano
for year in years:
    year_int = int(year)
    # Filtrar contratos do ano específico
    contr_year = contr_por_ano[contr_por_ano['ano_contrato'] == year_int].copy()
    
    if not contr_year.empty:
        # Merge temporário para obter contrato do ano
        temp = comp_agg[['mapped_for_merge', 'n_moments']].merge(
            contr_year[['Nome_Produto', 'contrato_total']],
            left_on='mapped_for_merge',
            right_on='Nome_Produto',
            how='left'
        )
        
        # Calcular contrato por momento
        contrato_total_ano = temp['contrato_total'].fillna(0.0)
        comp_agg[f'contrato_{year}'] = contrato_total_ano / comp_agg['n_moments'].replace(0, 1)
        
        registros_com_contrato = (comp_agg[f'contrato_{year}'] > 0).sum()
        print(f'   ✓ Ano {year}: {registros_com_contrato} registros com contrato (média: {comp_agg[f"contrato_{year}"].mean():.2f})')
    else:
        print(f'   ⚠️ Ano {year}: sem dados de contrato')

# Também calcular média geral de contratos como fallback
if not contr_total.empty:
    comp_agg = comp_agg.merge(contr_total, left_on='mapped_for_merge', right_on='Nome_Produto', how='left')
    comp_agg['contrato_total_geral'] = comp_agg['contrato_total_geral'].fillna(0.0)
    comp_agg['contrato_per_momento'] = comp_agg['contrato_total_geral'] / comp_agg['n_moments'].replace(0, 1)
else:
    comp_agg['contrato_per_momento'] = 0.0

# 7. CALCULAR MESES POR MOMENTO
print('\n7. Calculando features adicionais...')
comp_agg['meses_por_momento'] = comp_agg['n_moments'].apply(
    lambda n: 6 if n <= 2 else (4 if n == 3 else 2)
)

# 8. SELECIONAR COLUNAS FINAIS
print('\n8. Preparando dataset final...')
colunas_finais = [
    'COLECAO',
    'NOME_TRATADO',
    'MOMENTO',
    'n_registros',
    'meses_por_momento',
    'n_moments',
    'contrato_per_momento',  # Média geral (fallback)
    'contrato_2022',          # Contrato específico de 2022
    'contrato_2023',          # Contrato específico de 2023
    'contrato_2024',          # Contrato específico de 2024
    'contrato_2025',          # Contrato específico de 2025
    '2022',
    '2023',
    '2024',
    '2025'
]

comp_agg_final = comp_agg[colunas_finais].copy()

# 9. ESTATÍSTICAS
print('\n9. Estatísticas do dataset:')
print(f'   Total de registros: {len(comp_agg_final)}')
print(f'   Coleções únicas: {comp_agg_final["COLECAO"].nunique()}')
print(f'   Livros únicos: {comp_agg_final["NOME_TRATADO"].nunique()}')
print(f'   Momentos únicos: {comp_agg_final["MOMENTO"].nunique()}')
print(f'\n   Distribuição de tiragem 2025:')
print(f'   - Média: {comp_agg_final["2025"].mean():.2f}')
print(f'   - Mediana: {comp_agg_final["2025"].median():.2f}')
print(f'   - Std: {comp_agg_final["2025"].std():.2f}')
print(f'   - Min: {comp_agg_final["2025"].min():.2f}')
print(f'   - Max: {comp_agg_final["2025"].max():.2f}')
print(f'\n   Contratos por ano:')
for year in ['2022', '2023', '2024', '2025']:
    col = f'contrato_{year}'
    if col in comp_agg_final.columns:
        media = comp_agg_final[col].mean()
        com_contrato = (comp_agg_final[col] > 0).sum()
        print(f'   - {year}: {com_contrato} registros com contrato (média: {media:.2f})')

# 10. SALVAR
print(f'\n10. Salvando arquivo...')
# 10. SALVAR
print(f'\n10. Salvando arquivo...')
comp_agg_final.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')
print(f'   ✓ Arquivo salvo em: {OUTPUT_PATH}')

# 11. VISUALIZAR PRIMEIRAS LINHAS
print('\n11. Primeiras 5 linhas:')
print(comp_agg_final.head())

print('\n' + '='*80)
print('✅ EXPORTAÇÃO CONCLUÍDA COM CONTRATOS POR ANO')
print('='*80)
print(f'\nArquivo gerado: {OUTPUT_PATH}')
print(f'\n📊 Features de contrato por ano disponíveis:')
print(f'  - contrato_2022: Contratos específicos para o ano letivo 2022')
print(f'  - contrato_2023: Contratos específicos para o ano letivo 2023')
print(f'  - contrato_2024: Contratos específicos para o ano letivo 2024')
print(f'  - contrato_2025: Contratos específicos para o ano letivo 2025')
print(f'  - contrato_per_momento: Média geral (fallback)')
print(f'\nPara usar no Streamlit:')
print(f'  1. Execute: streamlit run app.py')
print(f'  2. Faça upload do arquivo: {OUTPUT_PATH}')
print(f'  3. Selecione o ano-alvo e treine os modelos')
