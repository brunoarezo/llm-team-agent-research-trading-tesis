import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 220, "int"),
    "umbral_entrada": (1.5, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (40, 320, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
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
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"].to_numpy()
    n = len(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -umbral_entrada:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= umbral_entrada:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = abs(zi) <= umbral_salida
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (reverted or timed_out):
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (reverted or timed_out):
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto