import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# ------------------------------------------------
# CONFIGURAÇÃO DO APP
# ------------------------------------------------
st.set_page_config(
    page_title="Dashboard de Tiragem",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado para melhor UX
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    div[data-testid="metric-container"] {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">Dashboard de Análise de Tiragem</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Análise estratégica de tiragem de publicações por ano, coleção e componente</p>', unsafe_allow_html=True)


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
# FILTROS GERAIS (sidebar)
# ------------------------------------------------
with st.sidebar:
    st.header("Filtros de Análise")
    st.markdown("---")
    
    anos_sel = st.multiselect(
        "Ano Letivo",
        sorted(df["ANO_LETIVO"].unique()),
        default=sorted(df["ANO_LETIVO"].unique()),
        help="Selecione os anos para análise"
    )
    
    colecoes_sel = st.multiselect(
        "Coleção",
        sorted(df["COLECAO"].unique()),
        default=sorted(df["COLECAO"].unique()),
        help="Filtre por coleções específicas"
    )

    momentos_sel = st.multiselect(
        "Momento",
        sorted(df["MOMENTO"].unique()),
        default=sorted(df["MOMENTO"].unique()),
        help="Selecione os momentos de publicação"
    )

df_filt = df[
    (df["COLECAO"].isin(colecoes_sel)) &
    (df["MOMENTO"].isin(momentos_sel)) &
    (df["ANO_LETIVO"].isin(anos_sel))
]

# Métricas resumidas na sidebar
with st.sidebar:
    st.markdown("---")
    st.subheader("Dados Filtrados")
    st.metric("Total de Registros", f"{len(df_filt):,}")
    st.metric("Coleções Únicas", df_filt["COLECAO"].nunique())
    st.metric("Componentes Únicos", df_filt["NOME_TRATADO"].nunique())


# ------------------------------------------------
# TABS DO DASHBOARD
# ------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Visão Geral",
    "Análise por Coleção",
    "Análise por Componente",
    "Comparativo Temporal",
    "Dados Detalhados"
])


# ------------------------------------------------
# TAB 1 — VISÃO GERAL
# ------------------------------------------------
with tab1:
    st.subheader("Indicadores Principais")

    # KPIs em destaque
    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        total_final = df_filt["QTD_FINAL"].sum()
        st.metric(
            "Tiragem Total (Final)", 
            f"{total_final:,.0f}",
            help="Soma de todas as tiragens finais no período filtrado"
        )
    
    with c2:
        media_final = df_filt["QTD_FINAL"].mean()
        st.metric(
            "Tiragem Média (Final)", 
            f"{media_final:,.0f}",
            help="Média das tiragens finais por registro"
        )
    
    with c3:
        total_inicial = df_filt["QTD_INICIAL"].sum()
        variacao = ((total_final - total_inicial) / total_inicial * 100) if total_inicial > 0 else 0
        st.metric(
            "Variação Total", 
            f"{variacao:+.1f}%",
            delta=f"{total_final - total_inicial:,.0f}",
            help="Variação percentual entre tiragem inicial e final"
        )
    
    with c4:
        componentes = df_filt["NOME_TRATADO"].nunique()
        st.metric(
            "Total de Componentes", 
            componentes,
            help="Número de componentes únicos no filtro"
        )

    st.markdown("---")
    
    # Gráficos lado a lado
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("#### Evolução da Tiragem Total por Ano")
        
        df_year = df_filt.groupby("ANO_LETIVO").agg({
            "QTD_INICIAL": "sum",
            "QTD_FINAL": "sum"
        }).reset_index()
        
        fig_evolucao = go.Figure()
        
        fig_evolucao.add_trace(go.Scatter(
            x=df_year["ANO_LETIVO"],
            y=df_year["QTD_INICIAL"],
            mode='lines+markers',
            name='Tiragem Inicial',
            line=dict(color='#94a3b8', width=2),
            marker=dict(size=8)
        ))
        
        fig_evolucao.add_trace(go.Scatter(
            x=df_year["ANO_LETIVO"],
            y=df_year["QTD_FINAL"],
            mode='lines+markers',
            name='Tiragem Final',
            line=dict(color='#3b82f6', width=3),
            marker=dict(size=10)
        ))
        
        fig_evolucao.update_layout(
            height=400,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=40, b=0),
            xaxis_title="Ano Letivo",
            yaxis_title="Quantidade",
            yaxis=dict(tickformat=",")
        )
        
        st.plotly_chart(fig_evolucao, use_container_width=True)
    
    with col_right:
        st.markdown("#### Distribuição de Tiragem por Coleção")
        
        df_colecao = df_filt.groupby("COLECAO")["QTD_FINAL"].sum().sort_values(ascending=False).reset_index()
        
        fig_pizza = px.pie(
            df_colecao,
            values="QTD_FINAL",
            names="COLECAO",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        fig_pizza.update_layout(
            height=400,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=True,
            legend=dict(orientation="v", yanchor="middle", y=0.5)
        )
        
        fig_pizza.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Tiragem: %{value:,.0f}<br>Percentual: %{percent}<extra></extra>'
        )
        
        st.plotly_chart(fig_pizza, use_container_width=True)
    
    # Top 10 Componentes
    st.markdown("---")
    st.markdown("#### Top 10 Componentes por Tiragem Total")
    
    df_top10 = df_filt.groupby("NOME_TRATADO")["QTD_FINAL"].sum().sort_values(ascending=True).tail(10).reset_index()
    
    fig_top10 = px.bar(
        df_top10,
        x="QTD_FINAL",
        y="NOME_TRATADO",
        orientation='h',
        color="QTD_FINAL",
        color_continuous_scale="Blues"
    )
    
    fig_top10.update_layout(
        height=500,
        showlegend=False,
        xaxis_title="Tiragem Total",
        yaxis_title="",
        xaxis=dict(tickformat=","),
        margin=dict(l=0, r=0, t=20, b=0)
    )
    
    fig_top10.update_traces(
        hovertemplate='<b>%{y}</b><br>Tiragem: %{x:,.0f}<extra></extra>'
    )
    
    st.plotly_chart(fig_top10, use_container_width=True)


# ------------------------------------------------
# TAB 2 — ANÁLISE POR COLEÇÃO
# ------------------------------------------------
with tab2:
    st.subheader("Análise Detalhada por Coleção")
    
    # Seletor de coleção específica
    colecao_analise = st.selectbox(
        "Selecione uma coleção para análise detalhada",
        options=sorted(df_filt["COLECAO"].unique()),
        help="Escolha uma coleção para ver métricas específicas"
    )
    
    df_colecao_sel = df_filt[df_filt["COLECAO"] == colecao_analise]
    
    # Métricas da coleção
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Tiragem Total", f"{df_colecao_sel['QTD_FINAL'].sum():,.0f}")
    
    with col2:
        st.metric("Componentes", df_colecao_sel["NOME_TRATADO"].nunique())
    
    with col3:
        media_col = df_colecao_sel["QTD_FINAL"].mean()
        st.metric("Média por Componente", f"{media_col:,.0f}")
    
    with col4:
        anos_col = df_colecao_sel["ANO_LETIVO"].nunique()
        st.metric("Anos Cobertos", anos_col)
    
    st.markdown("---")
    
    # Evolução temporal da coleção
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("#### Evolução Anual da Coleção")
        
        df_col_ano = df_colecao_sel.groupby("ANO_LETIVO")["QTD_FINAL"].sum().reset_index()
        
        fig_col_ano = px.area(
            df_col_ano,
            x="ANO_LETIVO",
            y="QTD_FINAL",
            color_discrete_sequence=["#3b82f6"]
        )
        
        fig_col_ano.update_layout(
            height=350,
            xaxis_title="Ano Letivo",
            yaxis_title="Tiragem Total",
            yaxis=dict(tickformat=","),
            margin=dict(l=0, r=0, t=20, b=0),
            hovermode='x unified'
        )
        
        fig_col_ano.update_traces(
            hovertemplate='Ano: %{x}<br>Tiragem: %{y:,.0f}<extra></extra>'
        )
        
        st.plotly_chart(fig_col_ano, use_container_width=True)
    
    with col_b:
        st.markdown("#### Distribuição por Momento")
        
        df_momento = df_colecao_sel.groupby("MOMENTO")["QTD_FINAL"].sum().reset_index()
        
        fig_momento = px.bar(
            df_momento,
            x="MOMENTO",
            y="QTD_FINAL",
            color="MOMENTO",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        
        fig_momento.update_layout(
            height=350,
            xaxis_title="Momento",
            yaxis_title="Tiragem Total",
            yaxis=dict(tickformat=","),
            showlegend=False,
            margin=dict(l=0, r=0, t=20, b=0)
        )
        
        fig_momento.update_traces(
            hovertemplate='<b>%{x}</b><br>Tiragem: %{y:,.0f}<extra></extra>'
        )
        
        st.plotly_chart(fig_momento, use_container_width=True)
    
    # Tabela de componentes da coleção
    st.markdown("---")
    st.markdown("#### Componentes da Coleção")
    
    df_comp_tabela = (
        df_colecao_sel.groupby("NOME_TRATADO")
        .agg({
            "QTD_FINAL": ["sum", "mean", "max", "min"],
            "ANO_LETIVO": "count"
        })
        .reset_index()
    )
    
    df_comp_tabela.columns = ["Componente", "Tiragem Total", "Tiragem Média", "Máximo", "Mínimo", "Nº Registros"]
    df_comp_tabela = df_comp_tabela.sort_values("Tiragem Total", ascending=False)
    
    # Formatar números
    for col in ["Tiragem Total", "Tiragem Média", "Máximo", "Mínimo"]:
        df_comp_tabela[col] = df_comp_tabela[col].apply(lambda x: f"{x:,.0f}")
    
    st.dataframe(df_comp_tabela, use_container_width=True, hide_index=True)


# ------------------------------------------------
# TAB 3 — ANÁLISE POR COMPONENTE
# ------------------------------------------------
with tab3:
    st.subheader("Análise Detalhada por Componente")
    
    # Busca de componente
    busca = st.text_input(
        "Buscar componente",
        placeholder="Digite parte do nome do componente...",
        help="Filtre componentes por nome"
    )
    
    componentes_disponiveis = sorted(df_filt["NOME_TRATADO"].unique())
    
    if busca:
        componentes_disponiveis = [c for c in componentes_disponiveis if busca.lower() in c.lower()]
    
    componente_sel = st.selectbox(
        "Selecione um componente",
        options=componentes_disponiveis,
        help="Escolha um componente para análise"
    )
    
    df_comp_sel = df_filt[df_filt["NOME_TRATADO"] == componente_sel]
    
    # Métricas do componente
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Tiragem Total", f"{df_comp_sel['QTD_FINAL'].sum():,.0f}")
    
    with col2:
        st.metric("Anos Ativos", df_comp_sel["ANO_LETIVO"].nunique())
    
    with col3:
        variacao_comp = ((df_comp_sel["QTD_FINAL"].iloc[-1] - df_comp_sel["QTD_FINAL"].iloc[0]) / df_comp_sel["QTD_FINAL"].iloc[0] * 100) if len(df_comp_sel) > 1 and df_comp_sel["QTD_FINAL"].iloc[0] > 0 else 0
        st.metric("Variação", f"{variacao_comp:+.1f}%")
    
    with col4:
        desvio = df_comp_sel["QTD_FINAL"].std()
        st.metric("Desvio Padrão", f"{desvio:,.0f}")
    
    st.markdown("---")
    
    # Histórico do componente
    st.markdown("#### Histórico de Tiragem do Componente")
    
    df_comp_hist = df_comp_sel.groupby("ANO_LETIVO")["QTD_FINAL"].sum().reset_index()
    
    fig_comp_hist = go.Figure()
    
    fig_comp_hist.add_trace(go.Scatter(
        x=df_comp_hist["ANO_LETIVO"],
        y=df_comp_hist["QTD_FINAL"],
        mode='lines+markers',
        name='Tiragem',
        line=dict(color='#10b981', width=3),
        marker=dict(size=10),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.1)'
    ))
    
    # Adicionar linha de média
    media_comp = df_comp_hist["QTD_FINAL"].mean()
    fig_comp_hist.add_hline(
        y=media_comp,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Média: {media_comp:,.0f}",
        annotation_position="right"
    )
    
    fig_comp_hist.update_layout(
        height=400,
        xaxis_title="Ano Letivo",
        yaxis_title="Tiragem",
        yaxis=dict(tickformat=","),
        margin=dict(l=0, r=0, t=20, b=0),
        hovermode='x unified',
        showlegend=False
    )
    
    fig_comp_hist.update_traces(
        hovertemplate='Ano: %{x}<br>Tiragem: %{y:,.0f}<extra></extra>'
    )
    
    st.plotly_chart(fig_comp_hist, use_container_width=True)
    
    # Estatísticas descritivas
    st.markdown("---")
    st.markdown("#### Estatísticas Descritivas")
    
    col_stats1, col_stats2 = st.columns(2)
    
    with col_stats1:
        stats_df = pd.DataFrame({
            "Métrica": ["Mínimo", "Máximo", "Média", "Mediana", "Desvio Padrão"],
            "Valor": [
                f"{df_comp_sel['QTD_FINAL'].min():,.0f}",
                f"{df_comp_sel['QTD_FINAL'].max():,.0f}",
                f"{df_comp_sel['QTD_FINAL'].mean():,.0f}",
                f"{df_comp_sel['QTD_FINAL'].median():,.0f}",
                f"{df_comp_sel['QTD_FINAL'].std():,.0f}"
            ]
        })
        
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    
    with col_stats2:
        # Box plot
        fig_box = go.Figure()
        
        fig_box.add_trace(go.Box(
            y=df_comp_sel["QTD_FINAL"],
            name="",
            marker_color='#6366f1',
            boxmean='sd'
        ))
        
        fig_box.update_layout(
            height=300,
            yaxis_title="Tiragem",
            yaxis=dict(tickformat=","),
            margin=dict(l=0, r=0, t=20, b=0),
            showlegend=False
        )
        
        st.plotly_chart(fig_box, use_container_width=True)


# ------------------------------------------------
# TAB 4 — COMPARATIVO TEMPORAL
# ------------------------------------------------
with tab4:
    st.subheader("Comparativo Temporal entre Coleções")
    
    # Seletor de coleções para comparar
    colecoes_comparar = st.multiselect(
        "Selecione coleções para comparar",
        options=sorted(df_filt["COLECAO"].unique()),
        default=sorted(df_filt["COLECAO"].unique())[:3] if len(df_filt["COLECAO"].unique()) >= 3 else sorted(df_filt["COLECAO"].unique()),
        help="Escolha até 5 coleções para visualização"
    )
    
    if len(colecoes_comparar) > 0:
        df_comparativo = df_filt[df_filt["COLECAO"].isin(colecoes_comparar)]
        
        df_comp_ano = (
            df_comparativo.groupby(["ANO_LETIVO", "COLECAO"])["QTD_FINAL"]
            .sum()
            .reset_index()
        )
        
        fig_comparativo = px.line(
            df_comp_ano,
            x="ANO_LETIVO",
            y="QTD_FINAL",
            color="COLECAO",
            markers=True,
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        
        fig_comparativo.update_layout(
            height=500,
            xaxis_title="Ano Letivo",
            yaxis_title="Tiragem Total",
            yaxis=dict(tickformat=","),
            legend_title="Coleção",
            hovermode='x unified',
            margin=dict(l=0, r=0, t=20, b=0)
        )
        
        fig_comparativo.update_traces(
            line=dict(width=3),
            marker=dict(size=8),
            hovertemplate='%{y:,.0f}<extra></extra>'
        )
        
        st.plotly_chart(fig_comparativo, use_container_width=True)
        
        # Tabela de crescimento
        st.markdown("---")
        st.markdown("#### Taxa de Crescimento Anual por Coleção (%)")
        
        df_crescimento = df_comp_ano.pivot(index="ANO_LETIVO", columns="COLECAO", values="QTD_FINAL")
        df_crescimento_pct = df_crescimento.pct_change() * 100
        
        # Formatar com cores
        styled_df = df_crescimento_pct.style.format("{:.1f}%", na_rep="—").background_gradient(
            cmap="RdYlGn",
            axis=None,
            vmin=-20,
            vmax=20
        )
        
        st.dataframe(styled_df, use_container_width=True)
    else:
        st.info("Selecione pelo menos uma coleção para comparação")


# ------------------------------------------------
# TAB 5 — DADOS DETALHADOS
# ------------------------------------------------
with tab5:
    st.subheader("Dados Detalhados Filtrados")
    
    # Opções de exportação
    col_export1, col_export2 = st.columns([1, 4])
    
    with col_export1:
        formato_export = st.selectbox("Formato", ["CSV", "Excel"])
    
    with col_export2:
        if formato_export == "CSV":
            csv_data = df_filt.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(
                "Download CSV",
                data=csv_data,
                file_name=f"tiragem_filtrada_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                type="primary"
            )
    
    st.markdown("---")
    
    # Tabela interativa
    st.dataframe(
        df_filt,
        use_container_width=True,
        height=600,
        column_config={
            "QTD_INICIAL": st.column_config.NumberColumn("Qtd Inicial", format="%d"),
            "QTD_FINAL": st.column_config.NumberColumn("Qtd Final", format="%d"),
            "ANO_LETIVO": st.column_config.NumberColumn("Ano", format="%d")
        }
    )
