# 📂 Organização de Arquivos

## Estrutura do Repositório

```
RPVMM-Poliedro-Desafio2/
│
├── 🚀 ARQUIVOS PRINCIPAIS (Essenciais para execução)
│   ├── app.py                      ★ Interface Streamlit principal
│   ├── requirements.txt            ★ Dependências do projeto
│   ├── README.md                   📖 Documentação principal
│   └── .gitignore                  🚫 Arquivos ignorados pelo Git
│
├── 📂 data/                        ★ Dados brutos de entrada
│   ├── Desafio 2 - Tiragem - Base de Dados - Base por Componente.csv
│   └── Desafio 2 - Tiragem - Base de Dados - Base por Coleção.csv
│
├── 🔧 scripts/                     ★ Scripts de processamento
│   └── export_comp_agg.py          Processa CSVs → dados_base.csv
│
├── 💾 models/                      ★ Dados processados e modelos
│   └── dados_base.csv              Dataset pronto para ML (auto-gerado)
│
└── 📓 notebooks/                   📊 Análises exploratórias (opcional)
    ├── analise_BasePorColecao.ipynb
    ├── modelo_analise_de_vies.ipynb
    └── modelo_tiragem_best_model.ipynb
```

---

## 📋 Detalhamento de Arquivos

### ⭐ Arquivos Essenciais

#### `app.py` 
**Função:** Interface web Streamlit  
**Descrição:** Aplicação principal com interface gráfica para previsão de tiragem  
**Dependências:** Todos os pacotes em requirements.txt  
**Como usar:** `streamlit run app.py`

#### `requirements.txt`
**Função:** Lista de dependências Python  
**Descrição:** Todas as bibliotecas necessárias com versões específicas  
**Como usar:** `pip install -r requirements.txt`

#### `README.md`
**Função:** Documentação completa do projeto  
**Descrição:** Guia de instalação, uso e desenvolvimento  
**Público:** Desenvolvedores e usuários

---

### 📂 Pasta: `data/`

**Propósito:** Armazenar dados brutos originais (input)  
**Não modificar:** Estes são os dados fonte originais

#### `Desafio 2 - Tiragem - Base de Dados - Base por Componente.csv`
- **Conteúdo:** Dados detalhados por componente/produto
- **Colunas:** COLECAO, NOME_TRATADO, MOMENTO, ano, quantidade, etc.
- **Uso:** Input principal para processamento

#### `Desafio 2 - Tiragem - Base de Dados - Base por Coleção.csv`
- **Conteúdo:** Dados de contratos por coleção
- **Colunas:** Nome_Produto, Ano, Quantidade_Contratada, etc.
- **Uso:** Features de contrato para o modelo ML

---

### 🔧 Pasta: `scripts/`

**Propósito:** Scripts de processamento e transformação de dados

#### `export_comp_agg.py`
**Função:** Processa dados brutos → dados prontos para ML  
**Input:** CSVs da pasta `data/`  
**Output:** `models/dados_base.csv`  
**Processamento:**
1. Lê Base por Componente
2. Lê Base por Coleção (contratos)
3. Agrega dados por produto
4. Faz fuzzy matching de nomes
5. Cria features por ano (2022-2025)
6. Gera arquivo consolidado

**Como executar:**
```bash
python scripts/export_comp_agg.py
```
**Ou:** Usar botão "🔄 Gerar Dados Base" no app

---

### 💾 Pasta: `models/`

**Propósito:** Dados processados e modelos treinados

#### `dados_base.csv`
**Status:** ⚙️ Auto-gerado  
**Função:** Dataset ML-ready  
**Gerado por:** `scripts/export_comp_agg.py`  
**Colunas:**
- `COLECAO`: Categoria do produto
- `NOME_TRATADO`: Nome padronizado
- `MOMENTO`: Fase do produto
- `n_registros`, `meses_por_momento`, `n_moments`: Agregações
- `contrato_per_momento`: Média de contratos
- `contrato_2022`, `contrato_2023`, `contrato_2024`, `contrato_2025`: Contratos por ano
- `2022`, `2023`, `2024`, `2025`: Tiragem histórica por ano

**Não versionado:** Pode ser regenerado a qualquer momento  
**Regenerar:** Botão no app ou script manualmente

---

### 📓 Pasta: `notebooks/`

**Propósito:** Análises exploratórias e desenvolvimento  
**Status:** 📚 Opcional (não necessário para produção)  
**Uso:** Pesquisa, experimentação, documentação de decisões

#### `analise_BasePorColecao.ipynb`
- **Conteúdo:** Análise exploratória dos dados de coleção
- **Uso:** Entender padrões nos dados brutos

#### `modelo_analise_de_vies.ipynb`
- **Conteúdo:** Análise de viés dos modelos
- **Uso:** Validar qualidade e fairness das previsões

#### `modelo_tiragem_best_model.ipynb`
- **Conteúdo:** Experimentação de modelos ML
- **Uso:** Comparação de algoritmos, seleção do melhor modelo

**Nota:** O app não depende destes notebooks. São apenas para desenvolvimento.

---

## 🔄 Fluxo de Dados

```
┌─────────────────────────────────────────────────────────────┐
│                    DADOS BRUTOS                             │
│  data/Base por Componente.csv + Base por Coleção.csv       │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│               PROCESSAMENTO                                 │
│  scripts/export_comp_agg.py                                │
│  - Agregação por produto                                   │
│  - Fuzzy matching de nomes                                 │
│  - Features por ano                                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              DADOS PROCESSADOS                              │
│  models/dados_base.csv                                     │
│  - 15 colunas de features                                  │
│  - ~60 produtos                                            │
│  - Dados de 2022-2025                                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                 APLICAÇÃO ML                                │
│  app.py                                                     │
│  - Load data (auto ou upload)                              │
│  - Feature engineering dinâmico                            │
│  - Treinamento de 2 modelos LightGBM                       │
│  - Previsões para anos futuros                             │
│  - Interface Streamlit                                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🗑️ Arquivos Removidos (Limpeza)

Durante a reorganização, os seguintes arquivos foram **removidos** por serem:
- ❌ Duplicados
- ❌ Obsoletos  
- ❌ Desnecessários para execução

### Removidos da raiz:
- `export_comp_agg.py` → **Duplicado** (já existe em `scripts/`)
- `requirements_streamlit.txt` → **Duplicado** (mesmas deps que requirements.txt)
- `install_streamlit.sh` → **Desnecessário** (pip install basta)
- `README_STREAMLIT.md` → **Obsoleto** (substituído por README.md)
- `QUICKSTART.md` → **Obsoleto** (informações agora em README.md)

### Removidos de scripts/:
- `plot_all_preds_2025.py` → **Análise única** (funcionalidade já no app)

### Pastas removidas:
- `docs/` → **Vazia**
- `output/` → **Obsoleta** (substituída por `models/`)

### Movidos para notebooks/:
- `analise_BasePorColecao.ipynb` → Organização
- `modelo_analise_de_vies.ipynb` → Organização
- `modelo_tiragem_best_model.ipynb` → Organização

---

## ✅ Checklist de Arquivos Necessários

Para executar o app, você precisa de:

- [x] `app.py`
- [x] `requirements.txt`
- [x] `data/Base por Componente.csv`
- [x] `data/Base por Coleção.csv`
- [x] `scripts/export_comp_agg.py`

Arquivos auto-gerados (não precisa ter inicialmente):
- [ ] `models/dados_base.csv` → Gera ao clicar "Gerar Dados Base"

Arquivos opcionais:
- [ ] `notebooks/*.ipynb` → Apenas para desenvolvimento/análise
- [ ] `README.md` → Documentação
- [ ] `.gitignore` → Controle de versão

---
