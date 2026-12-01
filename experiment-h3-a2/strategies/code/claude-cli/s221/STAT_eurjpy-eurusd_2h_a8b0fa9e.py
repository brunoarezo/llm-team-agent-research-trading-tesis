import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del spread eurjpy-eurusd invertido
#
# Comprar eurjpy y vender eurusd (con nocional igual en ambas patas) deja,
# algebraicamente, una exposicion larga a usdjpy con el euro cancelado:
#   log(eurjpy) - log(eurusd) = log(eurjpy/eurusd) = log(usdjpy) (aprox.)
#
# El residuo r = log(close_eurjpy) - log(close_eurusd) se dislocara cuando
# entre flujo de posicionamiento en eurjpy (carry retail/fondos) sin que
# usdjpy se mueva. Esa dislocacion revierte cuando el arbitraje triangular
# cierra el hueco. Operamos el z-score de r contra su propia historia
# reciente (media y desviacion tipica moviles, calculadas solo con barras
# cerradas).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # barras de lookback para media/desv. del spread
    "entry_z": (1.0, 3.0, "float"),   # umbral de z-score para entrar
    "exit_z": (-1.0, 1.0, "float"),   # umbral de z-score para salir (cruce en sentido contrario)
    "hold_max": (5, 60, "int"),       # barras maximas en posicion antes de forzar salida
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    """
    df_a = eurjpy, df_b = eurusd (mismo indice temporal, barras cerradas).

    Devuelve el spread continuo (log-ratio), su media y desviacion movil
    causales, y el z-score resultante.
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    """
    Largo del spread = comprar eurjpy (A) y vender eurusd (B): se activa
    cuando el z-score cae por debajo de -entry_z (spread barato).
    Corto del spread = vender eurjpy (A) y comprar eurusd (B): se activa
    cuando el z-score sube por encima de +entry_z (spread caro).

    Salida: cuando el z-score cruza exit_z en la direccion contraria a la
    entrada, o tras hold_max barras desde que se abrio la posicion.
    """
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["zscore"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if zi >= exit_z or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if zi <= exit_z or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto