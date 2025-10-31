import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_CSV = os.path.join(ROOT, 'models', 'predicoes_modelo_enriquecido_2025.csv')
OUT_PNG = os.path.join(ROOT, 'models', 'true_vs_pred_2025.png')
OUT_RESID = os.path.join(ROOT, 'models', 'residuals_2025.png')

# Read
df = pd.read_csv(PRED_CSV)
if '2025' not in df.columns:
    raise SystemExit("Expected column '2025' with true values not found in CSV")
if 'pred' not in df.columns:
    raise SystemExit("Expected column 'pred' with predictions not found in CSV")

y_true = df['2025'].astype(float)
y_pred = df['pred'].astype(float)

# Metrics
mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred) ** 0.5
r2 = r2_score(y_true, y_pred)

print(f"Rows in CSV: {len(df)}")
print(f"MAE: {mae:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"R2: {r2:.6f}")

# True vs Pred plot
plt.figure(figsize=(8,8))
plt.scatter(y_true, y_pred, alpha=0.6, s=20)
mn = min(y_true.min(), y_pred.min())
mx = max(y_true.max(), y_pred.max())
pad = (mx - mn) * 0.02
plt.plot([mn - pad, mx + pad], [mn - pad, mx + pad], 'k--', linewidth=1)
plt.xlabel('True 2025')
plt.ylabel('Predicted')
plt.title('True vs Pred for all 2025 examples')
plt.grid(True)
# annotate metrics
txt = f"MAE={mae:.1f}\nRMSE={rmse:.1f}\nR2={r2:.4f}" 
plt.text(0.02, 0.98, txt, transform=plt.gca().transAxes,
         verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"Saved plot to: {OUT_PNG}")

# Residuals plot
res = y_true - y_pred
plt.figure(figsize=(8,4))
plt.scatter(y_true, res, alpha=0.6, s=20)
plt.axhline(0, color='k', linestyle='--')
plt.xlabel('True 2025')
plt.ylabel('Residual (True - Pred)')
plt.title('Residuals vs True (2025)')
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_RESID, dpi=150)
print(f"Saved residuals plot to: {OUT_RESID}")

# Print top contributors to error
df['abs_err'] = (y_true - y_pred).abs()
print('\nTop 10 absolute errors:')
print(df.sort_values('abs_err', ascending=False)[['COLECAO','NOME_TRATADO','MOMENTO','2025','pred','abs_err']].head(10).to_string(index=False))
