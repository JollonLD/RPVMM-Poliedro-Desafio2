# Correção do Problema do Scaler (2027)

## Problema Original

Ao executar `streamlit run app.py` e selecionar **2027**, o aplicativo falhava com:

```
ValueError: The feature names should match those that were passed during fit.
Feature names unseen at fit time:
- fat_2027
Feature names seen at fit time, yet now missing:
- fat_2022
```

## Análise da Causa

O problema tinha **duas causas relacionadas**:

### Causa 1: Criação de Colunas Extras no Shift

A função `shift_data_for_prediction()` estava criando uma **nova coluna `fat_2027`** ao invés de substituir valores nas colunas existentes.

```python
# ❌ ERRADO: Criava fat_2027
data_shifted['fat_2027'] = data_shifted['fat_2026']

# ✅ CORRETO: Substitui valores em fat_2025
data_shifted['fat_2025'] = data_shifted['fat_2026']
```

### Causa 2: Incompatibilidade Scaler vs Modelo

O **StandardScaler** é treinado com **TODAS** as colunas numéricas (incluindo `fat_2026`, que é o target):
- `scaler.feature_names_in_` = `['fat_2022', ..., 'fat_2026', 'Q1', 'Q2', 'Q3', 'ot', 'ps']`

Mas o **modelo XGBoost** é treinado **SEM** `fat_2026` (que é removido do X):
- `X.columns` = `['fat_2022', ..., 'fat_2025', 'Q1', 'Q2', 'Q3', 'ot', 'ps', 'livro_encoded']`

Na previsão, tentávamos normalizar com o scaler usando `X_columns`, que não tem `fat_2026`, causando o erro.

## Solução Implementada

### 1. Corrigir `shift_data_for_prediction()`

**Arquivo:** `app.py` (linhas 180-195)

Mudança: **substituir valores** ao invés de criar colunas.

```python
# Mapeamento: qual dado vai para qual coluna
mapeamento = {}
for ano_col in anos_modelo:
    ano_dado = ano_col + shift  # ex: 2022 + 1 = 2023
    col_modelo = f'fat_{ano_col}'  # fat_2022
    col_dado = f'fat_{ano_dado}'   # fat_2023
    
    if col_dado in data_shifted.columns:
        mapeamento[col_modelo] = col_dado

# Aplicar mapeamento (SUBSTITUIR valores)
for col_modelo, col_dado in mapeamento.items():
    data_shifted[col_modelo] = data_shifted[col_dado]
    # fat_2022 ← fat_2023
    # fat_2023 ← fat_2024
    # fat_2024 ← fat_2025
    # fat_2025 ← fat_2026
```

**Resultado:** Mantém colunas `fat_2022` a `fat_2026`, apenas com valores deslocados temporalmente.

### 2. Corrigir Normalização em `predict_all_books()`

**Arquivo:** `app.py` (linhas 575-609)

Mudança: normalizar **apenas colunas do scaler**, depois selecionar `X_columns`.

```python
# Identificar colunas numéricas (excluir livro_encoded)
colunas_numericas_para_normalizar = [col for col in X_columns if col != 'livro_encoded']

# Preparar dados para scaler (TODAS as colunas que ele conhece)
colunas_do_scaler = scaler.feature_names_in_.tolist()
colunas_para_normalizar = [col for col in colunas_numericas_para_normalizar 
                           if col in colunas_do_scaler]

# Normalizar usando colunas do scaler
dados_para_scaler = livro_temp[colunas_do_scaler]
dados_normalizados = scaler.transform(dados_para_scaler)

# Atualizar apenas as colunas normalizadas
for i, col in enumerate(colunas_do_scaler):
    if col in colunas_para_normalizar:
        livro_temp[col] = dados_normalizados[0][i]

# Agora selecionar X_columns (já normalizadas)
X_livro = livro_temp[X_columns].values
```

**Lógica:**
1. Normalizar com `colunas_do_scaler` (inclui `fat_2026`)
2. Usar apenas valores de `colunas_para_normalizar` (não inclui `fat_2026`)
3. Selecionar `X_columns` para o modelo

## Validação

### Teste Completo

**Arquivo:** `test_streamlit_flow.py`

```bash
python test_streamlit_flow.py
```

**Resultados:**
```
✅ Normalização bem-sucedida!
✅ Previsões geradas para 1018 livros!

Livros com previsão > 0: 935
Média: 4059.01
Mediana: 429.79
Min: 6.79
Max: 29514.33

Top 5 previsões:
1. PV L. Inglesa Livro 1                             : 29514.33
2. PV L. Inglesa Livro 2                             : 29514.33
3. PV Filosofia Livro U                              : 29204.16
4. PV Sociologia Livro U                             : 29198.39
5. PV Produção de Texto Livro U                      : 28870.52
```

### Comparação: Antes vs Depois

| Métrica | Antes (0s) | Depois |
|---------|------------|--------|
| **Média** | 0.00 | 4,059.01 |
| **Mediana** | 0.00 | 429.79 |
| **Max** | 0.00 | 29,514.33 |
| **Livros > 0** | 0 | 935 |

## Como Funciona o Rolling Window Agora

### Ano 2026 (Normal)
```
Dados disponíveis: fat_2022, fat_2023, fat_2024, fat_2025, fat_2026
Modelo treina com: fat_2022, fat_2023, fat_2024, fat_2025 → prever fat_2026
```

### Ano 2027 (Rolling Window)
```
Dados disponíveis: fat_2023, fat_2024, fat_2025, fat_2026
Shift temporal:
  fat_2022 ← fat_2023
  fat_2023 ← fat_2024
  fat_2024 ← fat_2025
  fat_2025 ← fat_2026

Modelo usa: fat_2022, fat_2023, fat_2024, fat_2025 → prever 2027
(que contêm valores de 2023-2026 deslocados)
```

### Ano 2028 (Rolling Window +2)
```
Dados disponíveis: fat_2024, fat_2025, fat_2026
Shift temporal:
  fat_2022 ← fat_2024
  fat_2023 ← fat_2025
  fat_2024 ← fat_2026
  fat_2025 ← dados inexistentes (NaN)

⚠️ Atenção: Faltarão dados reais para preencher fat_2025
```

## Próximos Passos

- [x] Corrigir função `shift_data_for_prediction()`
- [x] Corrigir normalização em `predict_all_books()`
- [x] Validar com teste completo (`test_streamlit_flow.py`)
- [ ] Testar no Streamlit interativo (`streamlit run app.py`)
- [ ] Validar previsões com dados reais de 2026

## Resumo da Correção

**Problema:** sklearn StandardScaler exige colunas EXATAS entre fit() e transform()

**Solução:**
1. **Shift:** Substituir valores ao invés de criar colunas
2. **Normalização:** Usar todas as colunas do scaler, depois selecionar apenas X_columns

**Resultado:** Previsões realistas para 2027 (média ~4,059 vs 0 antes)

---

**Data:** 2025-11-21  
**Versão:** 2.0 (Rolling Window Simplificado)
