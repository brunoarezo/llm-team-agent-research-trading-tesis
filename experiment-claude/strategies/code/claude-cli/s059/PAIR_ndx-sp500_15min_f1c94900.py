import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread NDX-SP500 por dislocación de una sola barra (no por
# z-score de nivel). Se opera el retorno diferencial de una barra descontando
# una beta rodante, no el nivel acumulado del spread, para evitar el ancla a
# una media no estacionaria.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "beta_win": (20, 200, "int"),    # ventana rodante para estimar beta (cov/var de retornos)
    "vol_win": (10, 100, "int"),     # ventana rodante para la desviación típica del residuo
    "umbral_z": (1.0, 3.0, "float"), # umbral en desviaciones típicas del residuo de una barra
    "hold_bars": (2, 40, "int"),     # barras fijas que se mantiene la posición tras entrar
}


def _sesion_americana(index):
    """True si la barra cae dentro de la sesión de contado 9:30-16:00 (hora
    en la que vienen indexados los datos, se asume horario del mercado)."""
    minutos = index.hour * 60 + index.minute
    return (minutos >= 9 * 60 + 30) & (minutos <= 16 * 60)


def indicators(df_a, df_b, beta_win, vol_win, umbral_z, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    # Beta rodante (causal: rolling() es siempre hacia atrás) entre los
    # retornos de una barra de ambos índices.
    cov_ab = r_a.rolling(beta_win).cov(r_b)
    var_b = r_b.rolling(beta_win).var()
    beta = cov_ab / var_b.replace(0.0, np.nan)

    # Residuo de una sola barra tras descontar el movimiento explicado por
    # el otro índice vía la beta rodante.
    d = r_a - beta * r_b

    d_std = d.rolling(vol_win).std()
    d_norm = d / d_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["beta"] = beta
    out["d"] = d
    out["d_std"] = d_std
    out["d_norm"] = d_norm
    return out


def generate_signals(df_a, df_b, beta_win, vol_win, umbral_z, hold_bars):
    ind = indicators(df_a, df_b, beta_win, vol_win, umbral_z, hold_bars)
    d_norm = ind["d_norm"]

    idx = df_a.index
    n = len(idx)

    en_sesion = _sesion_americana(idx)
    valido = d_norm.notna() & en_sesion

    # Spread barato (residuo del índice A muy por debajo de lo explicado por
    # B) -> largo spread. Spread caro -> corto spread.
    disparo_largo = (valido & (d_norm < -umbral_z)).to_numpy()
    disparo_corto = (valido & (d_norm > umbral_z)).to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0     # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if disparo_largo[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif disparo_corto[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if barras_en_pos >= hold_bars:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto