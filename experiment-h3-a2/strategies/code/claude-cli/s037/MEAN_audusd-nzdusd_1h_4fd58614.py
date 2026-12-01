import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Reversión del spread AUDUSD-NZDUSD tras desajuste de corto plazo
#
# Se opera el spread log(audusd) - log(nzdusd). Cuando su z-score (medido
# sobre una ventana móvil) se aleja demasiado de cero se asume un desajuste
# transitorio de flujo/ejecución entre las dos divisas commodity y se apuesta
# a que el spread revierte hacia su media reciente.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # ventana del z-score, razonable ~120
    "umbral_entrada": (1.0, 3.0, "float"),  # z para abrir, razonable ~1.8
    "umbral_salida": (0.1, 1.0, "float"),   # z para cerrar por reversión, ~0.3
    "umbral_stop": (2.5, 5.0, "float"),     # z para cerrar por ruptura, ~3.5
    "max_barras": (20, 120, "int"),         # barras máximas en posición, ~60
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    """
    Devuelve los valores continuos intermedios del spread AUDUSD-NZDUSD:
    spread, su media móvil, su desviación móvil y el z-score resultante.

    Solo usa información hasta la barra actual (rolling hacia atrás).
    """
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    """
    Traduce el z-score del spread en señales de entrada/salida del spread
    (largo = comprar A / vender B; corto = vender A / comprar B).

    Se simula barra a barra el estado de la posición del spread para poder
    aplicar la salida por tiempo (max_barras) y garantizar que las cuatro
    series sean mutuamente excluyentes en cada barra.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0       # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -umbral_entrada:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_entrada:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            reverted = zi > -umbral_salida
            broke = zi < -umbral_stop
            timed_out = bars_in_pos >= max_barras
            if reverted or broke or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            reverted = zi < umbral_salida
            broke = zi > umbral_stop
            timed_out = bars_in_pos >= max_barras
            if reverted or broke or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short