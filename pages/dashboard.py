import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------
# CONFIGURAÇÃO DO APP
# ------------------------------------------------
st.set_page_config(page_title="Dashboard Tiragem", layout="wide")

st.title("📊 Dashboard de Tiragens – Nova Base")


# ------------------------------------------------
# CARREGAR BASE
# ------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/TiragemDados.csv", encoding="utf-8")
    df.columns = df.columns.str.replace(" ", "_")
    return df

df = load_data()


# ------------------------------------------------
# FILTROS GERAIS (topo)
# ------------------------------------------------
st.markdown("### 🔍 Filtros Gerais")

col1, col2, col3 = st.columns([3, 2, 2])

with col1:
    colecoes_sel = st.multiselect(
        "Coleção:",
        sorted(df["COLECAO"].unique()),
        default=sorted(df["COLECAO"].unique())
    )

with col2:
    momentos_sel = st.multiselect(
        "Momento:",
        sorted(df["MOMENTO"].unique()),
        default=sorted(df["MOMENTO"].unique())
    )

with col3:
    anos_sel = st.multiselect(
        "Ano Letivo:",
        sorted(df["ANO_LETIVO"].unique()),
        default=sorted(df["ANO_LETIVO"].unique())
    )

df_filt = df[
    (df["COLECAO"].isin(colecoes_sel)) &
    (df["MOMENTO"].isin(momentos_sel)) &
    (df["ANO_LETIVO"].isin(anos_sel))
]

st.caption(f"📌 Registros filtrados: **{len(df_filt)}**")


# ------------------------------------------------
# TABS DO DASHBOARD
# ------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📌 Visão Geral",
    "📘 Coleções",
    "📙 Componentes",
    "🌳 Hierarquia"
])


# ------------------------------------------------
# TAB 1 — VISÃO GERAL
# ------------------------------------------------
with tab1:
    st.subheader("📌 Indicadores Gerais")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de Componentes", df_filt["NOME_TRATADO"].nunique())
    c2.metric("Total de Coleções", df_filt["COLECAO"].nunique())
    c3.metric("Tiragem Inicial Média", int(df_filt["QTD_INICIAL"].mean()))
    c4.metric("Tiragem Final Média", int(df_filt["QTD_FINAL"].mean()))

    st.markdown("### 📈 Evolução da Tiragem Final por Ano")

    df_year = df_filt.groupby("ANO_LETIVO")["QTD_FINAL"].sum().reset_index()

    fig_geral = px.line(
        df_year,
        x="ANO_LETIVO",
        y="QTD_FINAL",
        markers=True,
        title="Tiragem Total por Ano"
    )

    st.plotly_chart(fig_geral, use_container_width=True)


# ------------------------------------------------
# TAB 2 — COLEÇÕES
# ------------------------------------------------
with tab2:
    st.subheader("📘 Tiragem Média por Coleção")

    df_col = (
        df_filt.groupby(["ANO_LETIVO", "COLECAO"])["QTD_FINAL"]
        .mean()
        .reset_index()
    )

    fig_col = px.line(
        df_col,
        x="ANO_LETIVO",
        y="QTD_FINAL",
        color="COLECAO",
        markers=True,
        title="Tiragem Média por Coleção ao Longo dos Anos"
    )

    st.plotly_chart(fig_col, use_container_width=True)


# ------------------------------------------------
# TAB 3 — COMPONENTES
# ------------------------------------------------
with tab3:
    st.subheader("📙 Componentes por Coleção")

    df_comp = (
        df_filt.groupby(["COLECAO", "NOME_TRATADO"])["QTD_FINAL"]
        .sum()
        .reset_index()
    )

    fig_comp = px.bar(
        df_comp,
        x="COLECAO",
        y="QTD_FINAL",
        color="NOME_TRATADO",
        barmode="stack",
        title="Tiragem Final por Componente"
    )

    st.plotly_chart(fig_comp, use_container_width=True)


# ------------------------------------------------
# TAB 4 — HIERARQUIA (SANKEY CORRIGIDO)
# ------------------------------------------------
with tab4:

    st.subheader("🌳 Análise Hierárquica da Tiragem")

    # Criar níveis
    df_s = df_filt.copy()
    df_s["sistema"] = "Sistema: " + df_s["SISTEMA_DE_ENSINO"]
    df_s["segmento"] = "Segmento: " + df_s["SEGMENTO"]
    df_s["colecao_nivel"] = "Coleção: " + df_s["COLECAO"]
    df_s["momento_nivel"] = "Momento: " + df_s["MOMENTO"]
    df_s["produto"] = "Produto: " + df_s["NOME_TRATADO"]

    # Lista de nós únicos
    nodes = (
        pd.concat([
            df_s["sistema"],
            df_s["segmento"],
            df_s["colecao_nivel"],
            df_s["momento_nivel"],
            df_s["produto"],
        ])
        .unique()
        .tolist()
    )

    node_map = {name: idx for idx, name in enumerate(nodes)}

    # Listas para sankey
    source_list = []
    target_list = []
    value_list = []

    # Ligações hierárquicas
    ligacoes = [
        ("sistema", "segmento"),
        ("segmento", "colecao_nivel"),
        ("colecao_nivel", "momento_nivel"),
        ("momento_nivel", "produto"),
    ]

    for src, tgt in ligacoes:
        tt = (
            df_s.groupby([src, tgt])["QTD_FINAL"]
            .sum()
            .reset_index()
        )
        for _, row in tt.iterrows():
            source_list.append(node_map[row[src]])
            target_list.append(node_map[row[tgt]])
            value_list.append(row["QTD_FINAL"])

    # Construção do Sankey
    sankey_fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            label=nodes,
        ),
        link=dict(
            source=source_list,
            target=target_list,
            value=value_list,
        )
    )])

    sankey_fig.update_layout(title="Fluxo Hierárquico da Tiragem")

    st.plotly_chart(sankey_fig, use_container_width=True)


# ------------------------------------------------
# TABELA FINAL
# ------------------------------------------------
st.markdown("### 📋 Dados Filtrados")
st.dataframe(df_filt, use_container_width=True)
