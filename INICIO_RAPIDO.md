# 🚀 Guia Rápido de Início

## Para Usuários (Não-Técnicos)

### O que este projeto faz?
Prevê quantos produtos você precisará fabricar em anos futuros (2025-2027) com base no histórico de vendas.

### Como usar em 5 passos:

1. **Instale Python 3.8+** (se não tiver)
   - Baixe em: https://www.python.org/downloads/

2. **Abra o terminal** na pasta do projeto

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute o app:**
   ```bash
   streamlit run app.py
   ```

5. **Use a interface:**
   - Clique em "🔄 Gerar Dados Base" (primeira vez)
   - Selecione o ano desejado (2025, 2026, 2027)
   - Veja as previsões na aba "📈 Previsões"
   - Baixe os resultados em CSV

---

## Para Desenvolvedores

### Setup Completo

```bash
# Clone
git clone <repository-url>
cd RPVMM-Poliedro-Desafio2

# Ambiente virtual (recomendado)
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Dependências
pip install -r requirements.txt

# Executar
streamlit run app.py
```

### Estrutura Simplificada

```
📱 app.py              → Interface Streamlit (execute este)
📦 requirements.txt    → Dependências
📂 data/               → CSVs originais (input)
🔧 scripts/            → Processamento de dados
💾 models/             → Dados processados (output)
📓 notebooks/          → Análises (opcional)
```

### Comandos Úteis

```bash
# Processar dados manualmente
python scripts/export_comp_agg.py

# Verificar sintaxe
python -m py_compile app.py

# Limpar cache do Streamlit
streamlit cache clear

# Executar em porta diferente
streamlit run app.py --server.port 8502
```

### Fluxo de Dados

```
data/*.csv → scripts/export_comp_agg.py → models/dados_base.csv → app.py
```

---

## Solução de Problemas Comuns

### ❌ "ModuleNotFoundError: No module named 'streamlit'"
**Solução:** `pip install -r requirements.txt`

### ❌ "FileNotFoundError: dados_base.csv"
**Solução:** Clique em "🔄 Gerar Dados Base" no app

### ❌ "No module named 'pandas'"
**Solução:** Ative o ambiente virtual e reinstale deps

### ❌ App não abre no navegador
**Solução:** Acesse manualmente `http://localhost:8501`

### ❌ Previsões não aparecem
**Solução:** Verifique se o ano selecionado tem dados históricos

---

## 📚 Documentação Completa

- **README.md**: Documentação completa do projeto
- **ARQUIVOS.md**: Descrição detalhada de cada arquivo
- **REORGANIZACAO.md**: Histórico de mudanças na estrutura

---

## 🎯 Casos de Uso

### Caso 1: Previsão para 2025
1. Abra o app
2. Selecione "2025" no dropdown
3. Veja as previsões automáticas
4. Baixe o CSV se necessário

### Caso 2: Adicionar Dados Reais de 2025
1. Prepare CSV com colunas: `COLECAO`, `NOME_TRATADO`, `MOMENTO`, `2025`
2. No app, faça upload do arquivo
3. O modelo retreina automaticamente
4. Veja previsões atualizadas para 2026/2027

### Caso 3: Atualizar Dados Base
1. Substitua CSVs em `data/`
2. No app, clique "🔄 Gerar Dados Base"
3. Aguarde processamento
4. Modelos retreinam automaticamente

---

## ⚡ Dicas de Performance

- **Cache automático**: Não precisa recarregar dados toda vez
- **Auto-treino**: Modelos retreinam só quando necessário
- **Dados incrementais**: Adicione novos dados sem reprocessar tudo

---

## 🆘 Suporte

- **Erros no app**: Verifique o terminal onde rodou `streamlit run`
- **Dúvidas de uso**: Leia o README.md
- **Problemas técnicos**: Abra issue no GitHub

---

**Tempo estimado de setup:** 5-10 minutos  
**Pré-requisitos:** Python 3.8+  
**Sistema operacional:** Windows, Linux, macOS

✨ **Pronto para usar!**
