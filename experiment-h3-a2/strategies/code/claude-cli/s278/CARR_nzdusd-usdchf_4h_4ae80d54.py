import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (10, 80, "int"),
    "n_filtro": (10, 80, "int"),
    "n_pull": (2, 15, "int"),
    "umbral_pull": (0.005, 0.05, "float"),
}


def indicators(df_a, df_b, n_ancla, n_filtro, n_pull, umbral_pull):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ancla = close_a.rolling(n_ancla).mean()
    media_filtro = close_b.rolling(n_filtro).mean()

    filtro_financiacion = close_b > media_filtro

    retorno_pull = close_a.pct_change(n_pull)

    sobre_ancla = close_a > ancla
    bajo_ancla = close_a < ancla

    pullback_valido = (retorno_pull < 0) & (retorno_pull > -umbral_pull)

    out = pd.DataFrame(index=df_a.index)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["ancla"] = ancla
    out["media_filtro"] = media_filtro
    out["filtro_financiacion"] = filtro_financiacion
    out["retorno_pull"] = retorno_pull
    out["sobre_ancla"] = sobre_ancla
    out["bajo_ancla"] = bajo_ancla
    out["pullback_valido"] = pullback_valido

    return out


def generate_signals(df_a, df_b, n_ancla, n_filtro, n_pull, umbral_pull):
    ind = indicators(df_a, df_b, n_ancla, n_filtro, n_pull, umbral_pull)

    validos = ind["ancla"].notna() & ind["media_filtro"].notna() & ind["retorno_pull"].notna()

    entradas_largo = (
        ind["sobre_ancla"]
        & ind["filtro_financiacion"]
        & ind["pullback_valido"]
        & validos
    ).fillna(False)

    perdida_participacion = ind["bajo_ancla"].fillna(False)
    desapalancamiento_financiacion = (~ind["filtro_financiacion"]).fillna(False)

    salidas_largo = (perdida_participacion | desapalancamiento_financiacion) & validos
    salidas_largo = salidas_largo.fillna(False)

    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    entradas_largo = entradas_largo & ~entradas_corto
    salidas_largo = salidas_largo & ~salidas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto