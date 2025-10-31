# 📊 Sistema de Previsão de Tiragem - RPVMM Poliedro

Sistema de previsão de tiragem de produtos usando Machine Learning com interface web Streamlit.

## 🎯 Descrição

Aplicação que prediz a tiragem (quantidade de produção) de produtos para anos futuros, considerando:
- Histórico de vendas por ano
- Dados de contratos por ano
- Características dos produtos (coleção, momento, nome)
- Modelos de ML: previsão média + margem de segurança (Q75)

## 📁 Estrutura do Projeto

```
├── app.py                          # 🚀 Interface Streamlit principal
├── requirements.txt                # 📦 Dependências Python
├── README.md                       # 📖 Este arquivo
├── .gitignore                      # 🚫 Arquivos ignorados pelo Git
│
├── data/                           # 📂 Dados brutos (input)
│   ├── Desafio 2 - Tiragem - Base de Dados - Base por Componente.csv
│   └── Desafio 2 - Tiragem - Base de Dados - Base por Coleção.csv
│
├── scripts/                        # 🔧 Scripts de processamento
│   └── export_comp_agg.py         # Processa dados brutos → dados_base.csv
│
├── models/                         # 💾 Dados processados e modelos treinados
│   └── dados_base.csv             # Dataset ML-ready (gerado automaticamente)
│
└── notebooks/                      # 📓 Análises exploratórias (desenvolvimento)
    ├── analise_BasePorColecao.ipynb
    ├── modelo_analise_de_vies.ipynb
    └── modelo_tiragem_best_model.ipynb
```

## 🚀 Como Usar

### 1. Instalação

```bash
# Clone o repositório
git clone <repository-url>
cd RPVMM-Poliedro-Desafio2

# Crie um ambiente virtual (recomendado)
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instale as dependências
pip install -r requirements.txt
```

### 2. Executar o App

```bash
streamlit run app.py
```

O navegador abrirá automaticamente em `http://localhost:8501`

### 3. Usar a Interface

1. **Gerar Dados Base** (primeira vez):
   - Clique no botão "🔄 Gerar Dados Base"
   - Aguarde o processamento dos CSVs originais
   - O arquivo `models/dados_base.csv` será criado automaticamente

2. **Selecionar Ano**:
   - Escolha o ano para previsão (2025, 2026 ou 2027)
   - O modelo treina automaticamente ao mudar o ano

3. **Upload de Dados Novos** (opcional):
   - Se tiver dados reais de 2025, faça upload do CSV/Excel
   - O modelo incorpora os novos dados automaticamente

4. **Ver Previsões**:
   - Navegue pelas abas:
     - **📊 Visão Geral**: Métricas e estatísticas
     - **📈 Previsões**: Tabela com predições por produto
     - **🎯 Análise**: Gráficos e comparações

## 🔧 Processamento de Dados

### Script: `scripts/export_comp_agg.py`

**O que faz:**
1. Lê os CSVs da pasta `data/`
2. Agrega dados por componente
3. Integra contratos por ano (2022-2025)
4. Cria features: `contrato_2022`, `contrato_2023`, `contrato_2024`, `contrato_2025`
5. Gera `models/dados_base.csv`

**Executar manualmente:**
```bash
python scripts/export_comp_agg.py
```

**Nota:** O app executa isso automaticamente ao clicar em "Gerar Dados Base"

## 🤖 Modelos de Machine Learning

### Algoritmo: LightGBM (Gradient Boosting)

**Dois modelos complementares:**

1. **Modelo de Previsão Média**:
   - Objetivo: Prever tiragem média esperada
   - Loss function: MSE (Mean Squared Error)
   - Uso: Estimativa central

2. **Modelo Q75 (Margem de Segurança)**:
   - Objetivo: Prever quantil 75%
   - Loss function: Quantile regression (α=0.75)
   - Uso: Margem de segurança para não faltar produto

### Features Utilizadas

**Dinâmicas (variam por ano):**
- `2022`, `2023`, `2024`, `2025`: Tiragem histórica por ano
- `contrato_2022` até `contrato_2025`: Contratos por ano
- `contrato_atual`: Contrato do ano alvo

**Fixas:**
- `COLECAO`: Categoria do produto
- `MOMENTO`: Fase/momento do produto
- `n_registros`: Quantidade de registros históricos
- `meses_por_momento`: Duração média
- `n_moments`: Número de momentos
- `contrato_per_momento`: Contrato médio por momento

## 📊 Saídas do Modelo

Para cada produto, o sistema gera:
- **Previsão Média**: Tiragem esperada
- **Previsão Q75**: Tiragem com margem de segurança (+25%)
- **Intervalo de Confiança**: Faixa de variação esperada
- **Features Usadas**: Dados históricos considerados

## 🔄 Fluxo de Trabalho

```
┌─────────────────┐
│  Dados Brutos   │  data/*.csv
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ export_comp_agg │  scripts/export_comp_agg.py
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  dados_base.csv │  models/dados_base.csv
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Treinamento   │  app.py → train_models()
│   Auto ML       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Previsões     │  Interface Streamlit
│   Interativas   │  Tabelas + Gráficos
└─────────────────┘
```

## 📋 Requisitos

### Dependências Principais

- Python 3.8+
- streamlit >= 1.28.0
- pandas >= 2.0.0
- numpy >= 1.24.0
- lightgbm >= 4.0.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0

Ver `requirements.txt` para lista completa.

## 🎨 Funcionalidades

✅ **Auto-carregamento**: Dados base carregam automaticamente  
✅ **Auto-treinamento**: Modelos retreinam ao mudar ano/dados  
✅ **Auto-limpeza**: Cache limpa automaticamente quando necessário  
✅ **Geração de dados**: Botão único para processar CSVs  
✅ **Interface limpa**: Layout horizontal sem sidebar  
✅ **Visualizações**: Gráficos interativos e tabelas dinâmicas  
✅ **Exportação**: Download de previsões em CSV  

## 🛠️ Desenvolvimento

### Notebooks de Análise

Os notebooks em `notebooks/` contêm:
- Análise exploratória dos dados
- Testes de diferentes modelos
- Análise de viés e qualidade
- Experimentos de features

**Nota:** Notebooks são apenas para desenvolvimento/análise. O app não depende deles.

### Adicionar Novos Dados

Para incorporar dados de anos novos:

1. Adicione CSVs atualizados em `data/`
2. Atualize `scripts/export_comp_agg.py` se necessário
3. Clique em "Gerar Dados Base" no app
4. O modelo retreina automaticamente

## 🤝 Contribuindo

1. Fork o projeto
2. Crie uma branch (`git checkout -b feature/nova-feature`)
3. Commit suas mudanças (`git commit -m 'Adiciona nova feature'`)
4. Push para a branch (`git push origin feature/nova-feature`)
5. Abra um Pull Request

## 📝 Licença

[Adicione informações de licença aqui]

## 👥 Autores

RPVMM - Poliedro

## 📞 Suporte

Para dúvidas ou problemas:
- Abra uma issue no GitHub
- [Adicione informações de contato se necessário]

---

**Última atualização:** Outubro 2025  
**Versão:** 2.0
