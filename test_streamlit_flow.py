"""
Teste completo simulando o fluxo do Streamlit para previsões de 2027.
Valida que a correção do shift_data_for_prediction resolve o erro do scaler.
"""
import pandas as pd
from app import (
    prepare_pivot_data,
    encode_and_normalize_data,
    shift_data_for_prediction
)
from sklearn.model_selection import GridSearchCV
import xgboost as xgb

def test_streamlit_flow_2027():
    """Testa o fluxo completo do Streamlit para previsões de 2027."""
    
    print("=== TESTE FLUXO STREAMLIT COMPLETO (2027) ===\n")
    
    # 1. Carregar dados
    print("📥 1. Carregando dados...")
    df = pd.read_csv('data/TiragemDados.csv')
    print(f"   Dados carregados: {len(df)} registros")
    
    # 2. Preparar dados para treino (2026)
    print("\n🔧 2. Preparando dados para treino (2026)...")
    model_target_year = 2026
    data_pivot_2026 = prepare_pivot_data(df, model_target_year)
    print(f"   Pivot criado: {len(data_pivot_2026)} livros")
    
    # 3. Treinar modelo
    print("\n🎯 3. Treinando modelo...")
    X, y, label_encoder, scaler, scaler_y, data_pivot_encoded = encode_and_normalize_data(
        data_pivot_2026.copy(), 
        model_target_year
    )
    print(f"   Dados para treino: {len(X)} livros (com target > 0)")
    print(f"   Scaler configurado com: {scaler.feature_names_in_.tolist()}")
    
    # Treinar modelo simplificado (sem GridSearchCV para ser mais rápido)
    print("   Treinando XGBoost...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X, y)
    print(f"   ✅ Modelo treinado!")
    
    # 4. Preparar dados para previsão (2027)
    print("\n🔮 4. Preparando dados para previsão (2027)...")
    target_year = 2027
    data_pivot_2027 = prepare_pivot_data(df, target_year)
    print(f"   Pivot 2027: {len(data_pivot_2027)} livros")
    fat_cols_before = [c for c in data_pivot_2027.columns if 'fat_' in c]
    print(f"   Colunas antes do shift: {fat_cols_before}")
    
    # 5. Aplicar shift temporal
    print("\n🔄 5. Aplicando deslocamento temporal...")
    data_pivot_2027_shifted = shift_data_for_prediction(
        data_pivot_2027,
        target_year,
        model_target_year
    )
    print(f"   Shift aplicado!")
    fat_cols_after = sorted([c for c in data_pivot_2027_shifted.columns if 'fat_' in c])
    print(f"   Colunas após shift: {fat_cols_after}")
    
    # 6. Preparar dados para previsão (encoding + normalização)
    print("\n📊 6. Preparando dados para previsão...")
    
    # Codificar livro
    data_for_pred = data_pivot_2027_shifted.copy()
    data_for_pred['livro_encoded'] = label_encoder.transform(data_for_pred['livro'])
    
    # Selecionar features
    X_columns = X.columns.tolist()
    print(f"   Features do modelo: {X_columns}")
    
    # Identificar colunas numéricas (excluir livro_encoded)
    colunas_numericas_para_normalizar = [col for col in X_columns if col != 'livro_encoded']
    
    # TESTE CRÍTICO: Normalizar com scaler
    print("\n🔬 7. TESTE CRÍTICO: Normalização com scaler...")
    print(f"   Colunas do scaler: {scaler.feature_names_in_.tolist()}")
    print(f"   Colunas numéricas para normalizar: {colunas_numericas_para_normalizar}")
    
    # Preparar dados para scaler (apenas colunas que o scaler conhece)
    colunas_do_scaler = scaler.feature_names_in_.tolist()
    
    try:
        # Normalizar usando APENAS as colunas que o scaler conhece
        dados_para_scaler = data_for_pred[colunas_do_scaler]
        dados_normalizados = scaler.transform(dados_para_scaler)
        
        # Atualizar dados normalizados
        for i, col in enumerate(colunas_do_scaler):
            if col in colunas_numericas_para_normalizar:
                data_for_pred[col] = dados_normalizados[:, i]
        
        print(f"   ✅ Normalização bem-sucedida!")
    except Exception as e:
        print(f"   ❌ ERRO na normalização: {e}")
        raise
    
    # Selecionar features finais (agora normalizadas)
    X_pred = data_for_pred[X_columns]
    print(f"   Features finais: {X_pred.shape}")
    
    # 8. Fazer previsões
    print("\n🎯 8. Gerando previsões...")
    predictions_normalized = model.predict(X_pred)
    
    # Desnormalizar
    predictions = scaler_y.inverse_transform(predictions_normalized.reshape(-1, 1)).flatten()
    
    # Criar DataFrame de resultados
    resultados = pd.DataFrame({
        'livro': data_for_pred['livro'],
        f'previsao_{target_year}': predictions
    })
    
    print(f"   ✅ Previsões geradas para {len(resultados)} livros!")
    
    # 9. Analisar resultados
    print("\n📈 9. Análise dos resultados:")
    col_previsao = f'previsao_{target_year}'
    previsoes_positivas = resultados[resultados[col_previsao] > 0]
    
    print(f"   Livros com previsão > 0: {len(previsoes_positivas)}")
    if len(previsoes_positivas) > 0:
        print(f"   Média: {previsoes_positivas[col_previsao].mean():.2f}")
        print(f"   Mediana: {previsoes_positivas[col_previsao].median():.2f}")
        print(f"   Min: {previsoes_positivas[col_previsao].min():.2f}")
        print(f"   Max: {previsoes_positivas[col_previsao].max():.2f}")
        
        print("\n🎯 10. Top 5 previsões:")
        top5 = previsoes_positivas.nlargest(5, col_previsao)
        for i, (_, row) in enumerate(top5.iterrows(), 1):
            livro = row['livro'][:50]
            valor = row[col_previsao]
            print(f"   {i}. {livro:50s}: {valor:8.2f}")
    
    print("\n" + "="*70)
    print("🎉 TESTE COMPLETO: Correção do scaler funciona!")
    print("="*70)
    
    return resultados

if __name__ == '__main__':
    try:
        resultados = test_streamlit_flow_2027()
        if resultados is not None:
            print(f"\n✅ Teste concluído! {len(resultados)} previsões geradas.")
    except Exception as e:
        import traceback
        print(f"\n❌ ERRO: {e}")
        print(traceback.format_exc())
