import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Reversión del spread ndx - sp500 (par mean-reversion)
#
# r_t   = log(close_ndx_t) - log(close_sp500_t)
# z_t   = (r_t - SMA(r, ventana)) / STD(r, ventana)
#
# Largo del spread  (largo ndx / corto sp500)  cuando z < -z_entrada
# Corto del spread  (corto ndx / largo sp500)  cuando z > +z_entrada
# Cierre cuando z vuelve a |z| <= z_salida, o tras hold_max barras en posición.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana de SMA/STD del spread normalizado
    "z_entrada": (1.0, 3.0, "float"), # umbral de divergencia para abrir
    "z_salida": (0.0, 1.0, "float"),  # umbral de vuelta al centro para cerrar
    "hold_max": (24, 240, "int"),     # nº máximo de barras (1h) en posición
}


def _spread_zscore(df_a, df_b, ventana):
    """Alinea las dos series por índice común y calcula r, su media móvil,
    su desviación móvil y el z-score. Todo con datos hasta la barra actual."""
    common_index = df_a.index.intersection(df_b.index)

    close_a = df_a.loc[common_index, "close"].astype(float)
    close_b = df_b.loc[common_index, "close"].astype(float)

    r = np.log(close_a) - np.log(close_b)
    sma = r.rolling(window=ventana, min_periods=ventana).mean()
    std = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - sma) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return common_index, r, sma, std, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    common_index, r, sma, std, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(
        {
            "spread": r,
            "spread_sma": sma,
            "spread_std": std,
            "z": z,
        },
        index=common_index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    common_index, r, sma, std, z = _spread_zscore(df_a, df_b, ventana)

    n = len(common_index)
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi)

        if position == 0:
            if zi_valid and zi < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif zi_valid and zi > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            volver_centro = zi_valid and zi >= -z_salida
            if volver_centro or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            volver_centro = zi_valid and zi <= z_salida
            if volver_centro or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    idx = common_index
    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto