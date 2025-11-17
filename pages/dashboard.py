import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Dashboard de Análise", layout="wide")

st.title("📊 Dashboard de Análise de Tiragem e Contratos")

# ----------------------------
# CARREGAR DADOS
# ----------------------------
try:
    df = pd.read_csv("models/dados_base.csv")
    st.success("Dados carregados com sucesso!")
except:
    st.error("Erro: arquivo 'models/dados_base.csv' não encontrado.")
    st.stop()

# ----------------------------
# FILTROS LATERAIS
# ----------------------------
st.sidebar.header("Filtros")

colecoes = st.sidebar.multiselect("Coleção", df["COLECAO"].unique(), default=df["COLECAO"].unique())
momentos = st.sidebar.multiselect("Momento", df["MOMENTO"].unique(), default=df["MOMENTO"].unique())

df_filt = df[df["COLECAO"].isin(colecoes) & df["MOMENTO"].isin(momentos)]

st.subheader("📌 Dados Filtrados")
st.write(df_filt.head())

# ----------------------------
# INDICADORES
# ----------------------------
st.subheader("📈 Indicadores Gerais")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total de Produtos", len(df_filt))
col2.metric("Tiragem Média 2025", df_filt["2025"].mean().round(1))
col3.metric("Contrato Médio 2025", df_filt["contrato_2025"].mean().round(1))
col4.metric("Momentos Médios", df_filt["n_moments"].mean().round(1))

# ----------------------------
# GRÁFICO: SÉRIE HISTÓRICA (2022–2025)
# ----------------------------
st.subheader("📉 Evolução Histórica da Tiragem por Produto")

anos = ["2022", "2023", "2024", "2025"]

df_melt = df_filt.melt(
    id_vars=["NOME_TRATADO"],
    value_vars=anos,
    var_name="Ano",
    value_name="Tiragem"
)

fig_hist = px.line(
    df_melt,
    x="Ano",
    y="Tiragem",
    color="NOME_TRATADO",
    markers=True,
    title="Tiragem histórica por produto (2022–2025)"
)
st.plotly_chart(fig_hist, use_container_width=True)

# ----------------------------
# GRÁFICO: TIRAGEM POR COLEÇÃO
# ----------------------------
st.subheader("📘 Tiragem Média por Coleção")

df_media = df_filt.groupby("COLECAO")[anos].mean().reset_index()
df_media = df_media.melt(id_vars="COLECAO", var_name="Ano", value_name="Tiragem Média")

fig_colecao = px.bar(
    df_media,
    x="COLECAO",
    y="Tiragem Média",
    color="Ano",
    barmode="group",
    title="Média das Tiragens por Coleção"
)
st.plotly_chart(fig_colecao, use_container_width=True)

# ----------------------------
# GRÁFICO: CONTRATO vs TIRAGEM
# ----------------------------
st.subheader("📗 Relação entre Contrato e Tiragem")

fig_scatter = px.scatter(
    df_filt,
    x="contrato_2025",
    y="2025",
    color="COLECAO",
    size="n_registros",
    hover_name="NOME_TRATADO",
    title="Contrato 2025 vs Tiragem 2025"
)

st.plotly_chart(fig_scatter, use_container_width=True)

# ----------------------------
# TABELA FINAL
# ----------------------------
st.subheader("📋 Tabela Completa (dados filtrados)")
st.dataframe(df_filt, use_container_width=True)
