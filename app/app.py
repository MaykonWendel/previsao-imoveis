import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]

NOMES_CIDADE = {"Sao Paulo": "São Paulo"}
ROTULOS_ANIMAL = {"acept": "Aceita animais", "not acept": "Não aceita animais"}
ROTULOS_MOBILIA = {"furnished": "Mobiliado", "not furnished": "Sem mobília"}


def brl(valor: float) -> str:
    return "R$ " + f"{valor:,.0f}".replace(",", ".")


@st.cache_resource
def carregar():
    modelo = joblib.load(RAIZ / "models" / "modelo.joblib")
    meta = json.loads(
        (RAIZ / "models" / "metadados.json").read_text(encoding="utf-8"))
    return modelo, meta


st.set_page_config(page_title="Estimador de aluguel", page_icon="🏠")
modelo, meta = carregar()
lim, met = meta["limites"], meta["metricas"]

st.title("🏠 Estimador de aluguel")
st.caption("Estimativa do aluguel de imóveis em 5 cidades brasileiras, feita com "
            "Machine Learning (XGBoost). Baseada em anúncios de 2020, então os "
            "valores podem estar defasados.")

col1, col2 = st.columns(2)
with col1:
    cidade = st.selectbox("Cidade", meta["cidades"],
                index=meta["cidades"].index("Sao Paulo"),
                format_func=lambda c: NOMES_CIDADE.get(c, c))
    
    area = st.number_input("Área (m²)", int(lim["area"][0]), int(lim["area"][1]), 70)
    quartos = st.number_input("Quartos", int(lim["rooms"][0]), int(lim["rooms"][1]), 2)
    banheiros = st.number_input("Banheiros", int(lim["bathroom"][0]),
                                int(lim["bathroom"][1]), 1)
with col2:
    vagas = st.number_input("Vagas de garagem", int(lim["parking_spaces"][0]),
                            int(lim["parking_spaces"][1]), 1)
    andar = st.number_input("Andar (0 = casa)", int(lim["floor"][0]),
                            int(lim["floor"][1]), 3)
    animal = st.selectbox("Animais", meta["animal"],
                            index=meta["animal"].index("acept"),
                            format_func=lambda v: ROTULOS_ANIMAL.get(v, v))
    mobilia = st.selectbox("Mobília", meta["furniture"],
                            index=meta["furniture"].index("not furnished"),
                            format_func=lambda v: ROTULOS_MOBILIA.get(v, v))

if st.button("Estimar aluguel", type="primary"):
    entrada = pd.DataFrame([{
        "area": area, "rooms": quartos, "bathroom": banheiros,
        "parking_spaces": vagas, "floor": andar,
        "city": cidade, "animal": animal, "furniture": mobilia,
    }])[meta["colunas_entrada"]]
    pred = float(modelo.predict(entrada)[0])

    st.metric("Aluguel estimado (por mês)", brl(round(pred, -1)))
    st.caption(f"Nos testes, o erro médio do modelo foi de {brl(met['mae'])}. "
                "Trate o valor como uma referência, não como uma avaliação.")
    if pred > 5000:
        st.warning("Acima de cerca de R$ 5 mil, o modelo tende a subestimar o "
                    "aluguel (poucos imóveis de alto padrão nos dados).")

with st.expander("Sobre o modelo"):
    st.markdown(
        f"- **Modelo:** XGBoost, treinado com {met['linhas_treino']:,} imóveis\n"
        f"- **MAE (teste):** {brl(met['mae'])}\n"
        f"- **R² (teste):** {met['r2']:.2f}\n"
        f"- **Erro percentual mediano:** {met['erro_pct_mediano']:.0%}\n"
        "- **Dados:** Brazilian Houses to Rent (anúncios de 2020)\n"
        "- **Código:** [GitHub](https://github.com/MaykonWendel/previsao-imoveis)"
        .replace(",", ".")
    )