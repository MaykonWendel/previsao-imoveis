"""Treina o modelo final e salva em models/. Uso: python -m src.train"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (ALVO, NUM_BASE, colunas_entrada,
                        construir_preprocessador, limpar_dados)

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "raw" / "imoveis.csv"
PASTA_MODELOS = RAIZ / "models"

INCLUIR_TAXAS = False  # mesmo valor usado no notebook

# resultado do passo 6.1 (estes valores são só um ponto de partida)
PARAMS_XGB = {'subsample': 0.7,
'n_estimators': 400,
'min_child_weight': 1,
'max_depth': 4,
'learning_rate': 0.05,
'colsample_bytree': 0.85}


def treinar():
    df = limpar_dados(pd.read_csv(CAMINHO_DADOS))

    cols = colunas_entrada(INCLUIR_TAXAS)
    X, y = df[cols], df[ALVO]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=X["city"]
    )

    modelo = Pipeline([
        ("prep", construir_preprocessador(INCLUIR_TAXAS)),
        ("reg", TransformedTargetRegressor(
            regressor=XGBRegressor(random_state=42, n_jobs=-1, **PARAMS_XGB),
            func=np.log1p, inverse_func=np.expm1)),
    ])
    modelo.fit(X_train, y_train)

    pred = modelo.predict(X_test)
    metricas = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(root_mean_squared_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "erro_pct_mediano": float(np.median(np.abs(pred - y_test) / y_test)),
        "linhas_treino": len(X_train),
        "linhas_teste": len(X_test),
    }

    PASTA_MODELOS.mkdir(exist_ok=True)
    joblib.dump(modelo, PASTA_MODELOS / "modelo.joblib", compress=3)

    # Informações que o app vai usar para montar o formulário
    metadados = {
        "incluir_taxas": INCLUIR_TAXAS,
        "colunas_entrada": cols,
        "cidades": sorted(df["city"].unique().tolist()),
        "animal": sorted(df["animal"].unique().tolist()),
        "furniture": sorted(df["furniture"].unique().tolist()),
        "limites": {c: [float(df[c].min()), float(df[c].max())] for c in NUM_BASE},
        "metricas": metricas,
    }
    (PASTA_MODELOS / "metadados.json").write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"MAE:  R$ {metricas['mae']:,.0f}")
    print(f"RMSE: R$ {metricas['rmse']:,.0f}")
    print(f"R²:   {metricas['r2']:.3f}")
    print(f"Erro percentual mediano: {metricas['erro_pct_mediano']:.1%}")
    print(f"Modelo salvo em {PASTA_MODELOS / 'modelo.joblib'}")


if __name__ == "__main__":
    treinar()