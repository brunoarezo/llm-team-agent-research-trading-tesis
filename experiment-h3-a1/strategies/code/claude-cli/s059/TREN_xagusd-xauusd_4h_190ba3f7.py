import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "filtro_n": (20, 150, "int"),
    "salida_n": (5, 40, "int"),
}


def indicators(df_a, df_b, donchian_n, filtro_n, salida_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Canal de Donchian de la plata (excluyendo la barra actual)
    donchian_high = close_a.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close_a.shift(1).rolling(salida_n).min()

    # Media móvil de filtro sobre el oro (dato ya cerrado)
    oro_sma = close_b.rolling(filtro_n).mean()

    out = pd.DataFrame(index=df_a.index)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["oro_sma"] = oro_sma
    out["oro_por_encima_sma"] = close_b > oro_sma
    out["oro_por_debajo_sma"] = close_b < oro_sma

    return out


def generate_signals(df_a, df_b, donchian_n, filtro_n, salida_n):
    ind = indicators(df_a, df_b, donchian_n, filtro_n, salida_n)

    close_a = ind["close_a"]
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    oro_por_encima_sma = ind["oro_por_encima_sma"]
    oro_por_debajo_sma = ind["oro_por_debajo_sma"]

    ruptura_alcista = close_a > donchian_high
    ruptura_bajista_salida = close_a < donchian_low_exit

    entradas_largo = (ruptura_alcista & oro_por_encima_sma).fillna(False)
    salidas_largo = (ruptura_bajista_salida | oro_por_debajo_sma).fillna(False)

    # Estrategia direccional pura: no se toman posiciones cortas del spread.
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto