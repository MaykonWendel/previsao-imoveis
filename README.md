# Previsão de aluguel de imóveis 🏠

Projeto de Machine Learning para estimar o valor do aluguel de imóveis brasileiros.

## Dados
- Fonte: OpenML
- Local: `data/raw/`
  
## Como obter os dados
```bash
python -c "from sklearn.datasets import fetch_openml; df = fetch_openml(data_id=42688, as_frame=True, parser='liac-arff').frame; df.to_csv('data/raw/imoveis.csv', index=False)"
```
## Resultados
Modelo final: XGBoost com log no alvo, sem condomínio e IPTU como entrada.

| Métrica (conjunto de teste) | Valor |
|---|---|
| MAE | R$ 1.338 |
| RMSE | R$ 2.178 |
| R² | 0,60 |
| Erro percentual mediano | 25,9% |

Baseline (mediana): MAE de R$ 2.308 em validação cruzada.

**Limitação:** o modelo subestima imóveis de alto padrão (acima de R$ 10 mil).

![Real vs previsto](reports/figures/real_vs_previsto.png)

## Como rodar
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib streamlit jupyter
python -c "from sklearn.datasets import fetch_openml; df = fetch_openml(data_id=42688, as_frame=True, parser='liac-arff').frame; df.to_csv('data/raw/imoveis.csv', index=False)"
python -m src.train
```