# 🏠 Previsão de aluguel de imóveis no Brasil

🔗 **[Testar o app](https://previsao-imoveis-mike.streamlit.app/)**

![App](reports/figures/teste1deploy.png)

Projeto de Machine Learning que estima o valor mensal do aluguel de imóveis em
cinco cidades brasileiras (São Paulo, Rio de Janeiro, Belo Horizonte, Porto
Alegre e Campinas), da análise dos dados ao app publicado.

## Dados
- **Fonte:** *Brazilian Houses to Rent* (Kaggle, autor rubenssjr), obtido pelo OpenML (id 42688).
- 10.692 imóveis e 13 colunas, anúncios de 2020 coletados por web scraping.
- Não há bairro nos dados, só a cidade.
- A pasta `data/raw/` não é versionada; veja abaixo como baixar.

## Metodologia
1. **Análise exploratória** (`notebooks/01_eda.ipynb`): distribuição do aluguel,
   outliers, correlações e diferenças entre cidades.
2. **Limpeza** (`src/features.py`): remoção de duplicatas e de erros de cadastro
   (valores acima do percentil 99,9 em área, condomínio, IPTU e aluguel, e
   andares acima de 50). De 10.692 para 10.292 imóveis (400 linhas, 3,7%).
3. **Vazamento de dados:** `total` e `fire_insurance` foram descartadas por serem
   calculadas a partir do aluguel (correlação de 0,97 e 0,99 com o alvo).
4. **Modelagem** (`notebooks/02_modelagem.ipynb`): aluguel em escala logarítmica,
   pré-processamento dentro de um `Pipeline`, validação cruzada com 5 folds nos
   dados de treino e avaliação final no teste, feita uma única vez.
5. **Reprodutibilidade:** `python -m src.train` refaz o modelo do zero.

## Resultados

Validação cruzada (treino), MAE em R$:

| Modelo | Sem condomínio/IPTU | Com condomínio/IPTU |
|---|---|---|
| Baseline (mediana) | 2.308 | 2.308 |
| Regressão linear | 1.562 | 1.534 |
| Random Forest | 1.385 | 1.253 |
| **XGBoost** | **1.334** | **1.241** |

Usar condomínio e IPTU como entrada melhora o MAE em cerca de R$ 93 (7%). Como
quem quer estimar um aluguel normalmente ainda não conhece esses valores, o
modelo final **não os usa**.

Resultado final no conjunto de teste (XGBoost, sem condomínio/IPTU):

| Métrica | Valor |
|---|---|
| MAE | R$ 1.338 |
| RMSE | R$ 2.178 |
| R² | 0,60 |
| Erro percentual mediano | 25,9% |

![Comparação de modelos](reports/figures/comparacao_modelos.png)
![Real vs previsto](reports/figures/real_vs_previsto.png)
![Importância das variáveis](reports/figures/importancia_variaveis.png)

As variáveis mais importantes, por permutação, são área, banheiros e cidade.

## Onde o modelo erra

| Faixa de aluguel real | Erro absoluto médio | Viés (previsto − real) |
|---|---|---|
| até R$ 2 mil | R$ 459 | +R$ 317 |
| R$ 2 a 5 mil | R$ 1.126 | +R$ 357 |
| R$ 5 a 10 mil | R$ 2.019 | −R$ 1.317 |
| acima de R$ 10 mil | R$ 5.228 | −R$ 5.171 |

Por cidade, o maior erro absoluto médio é em São Paulo (R$ 1.642), seguida por
Rio de Janeiro (R$ 1.212), Belo Horizonte (R$ 1.136), Campinas (R$ 754) e Porto
Alegre (R$ 623).

## Limitações
- O modelo **subestima imóveis de alto padrão**. Há poucos exemplos acima de
  R$ 10 mil e os dados parecem ter um teto em R$ 15.000 (231 anúncios, 2,2%,
  têm exatamente esse valor). Agrupar pelo valor real também exagera esse
  padrão por efeito estatístico.
- Os dados são de **2020**, então os valores estão defasados.
- Sem bairro, a precisão dentro de cada cidade é limitada.
- Com erro percentual mediano de cerca de 26%, o resultado é uma **estimativa**
  de referência, não uma avaliação imobiliária.
- Os cortes de outliers foram calculados antes da divisão treino/teste (efeito
  pequeno, mas existe).

## Como rodar
```bash
git clone https://github.com/MaykonWendel/previsao-imoveis.git
cd previsao-imoveis
python -m venv .venv
.venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt

# baixar os dados
python -c "import os; from sklearn.datasets import fetch_openml; os.makedirs('data/raw', exist_ok=True); df = fetch_openml(data_id=42688, as_frame=True, parser='liac-arff').frame; df.to_csv('data/raw/imoveis.csv', index=False)"

python -m src.train           # treina e salva o modelo em models/
streamlit run app/app.py      # abre o app localmente
```

## Estrutura
```
├── app/app.py            # app Streamlit
├── data/                 # dados (raw não versionado)
├── models/               # modelo treinado e metadados
├── notebooks/            # 01_eda e 02_modelagem
├── reports/figures/      # gráficos
├── src/features.py       # limpeza e pré-processamento
├── src/train.py          # treino reprodutível
├── requirements.txt      # dependências do app (versões fixas)
└── requirements-dev.txt  # inclui as dos notebooks
```

## Próximos passos
- Explicar cada previsão com SHAP.
- Mostrar um intervalo de valores em vez de um número só.
- Treinar com dados mais recentes e com bairro.

## Autor
Maykon Wendel · [GitHub](https://github.com/MaykonWendel)