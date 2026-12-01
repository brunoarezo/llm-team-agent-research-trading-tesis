import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Reversión del spread usdjpy/usdchf en 2h por z-score del
# cociente normalizado, con filtro de amplitud mínima en unidades de
# volatilidad reciente del propio spread.
#
# "Largo" = largo el spread = comprar usdjpy (A) y vender usdchf (B).
# "Corto" = corto el spread = vender usdjpy (A) y comprar usdchf (B).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # ventana de la media/desvío del spread (y de su volatilidad de retornos)
    "umbral_entrada": (1.0, 3.0, "float"),  # |z| mínimo para abrir posición
    "umbral_salida": (0.0, 1.5, "float"),   # |z| al que se cierra por reversión (hacia cero)
    "min_amp": (0.0, 2.0, "float"),         # múltiplo mínimo de la vol. de retornos del spread para operar
    "max_hold": (5, 100, "int"),            # barras máximas en posición
}


def _spread_log(df_a, df_b):
    # Cociente normalizado usdjpy/usdchf en escala logarítmica: log(A) - log(B)
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_amp, max_hold):
    """
    Devuelve los valores continuos intermedios usados por la estrategia,
    calculados exclusivamente con información disponible hasta cada barra
    (rolling causal, sin center=True ni shift negativo).
    """
    spread = _spread_log(df_a, df_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desvio = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - media) / desvio

    retorno_spread = spread.diff()
    vol_retorno = retorno_spread.rolling(ventana, min_periods=ventana).std()

    amplitud = (spread - media).abs()
    umbral_amplitud = min_amp * vol_retorno

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "zscore": zscore,
            "vol_retorno": vol_retorno,
            "amplitud": amplitud,
            "umbral_amplitud": umbral_amplitud,
            "umbral_entrada_sup": pd.Series(umbral_entrada, index=spread.index),
            "umbral_entrada_inf": pd.Series(-umbral_entrada, index=spread.index),
            "umbral_salida_sup": pd.Series(umbral_salida, index=spread.index),
            "umbral_salida_inf": pd.Series(-umbral_salida, index=spread.index),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_amp, max_hold):
    """
    Genera las cuatro series booleanas del spread (entradas/salidas largo y
    corto), excluyentes entre sí, respetando un tiempo máximo de permanencia
    (max_hold) desde la entrada.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, min_amp, max_hold)

    z = ind["zscore"]
    filtro_amplitud = ind["amplitud"] > ind["umbral_amplitud"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_amplitud.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if not np.isfinite(zi):
            continue

        if posicion == 0:
            if fi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_salida or barras_en_posicion >= max_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_salida or barras_en_posicion >= max_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto