import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (24, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "max_hold": (24, 500, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Pata A: log-precio de eurusd. Pata B invertida: -log(usdchf).
    log_a = np.log(close_a)
    log_b_inv = -np.log(close_b)

    # Spread = log_a - log_b_inv = log(eurusd) + log(usdchf) ~ log(eurchf)
    spread = log_a - log_b_inv

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b_inv": log_b_inv,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_hold)
    z = ind["zscore"]

    n = len(z)
    index = ind.index
    z_values = z.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -umbral_entrada:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif zi > umbral_entrada:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zi) <= umbral_salida or bars_held >= max_hold:
                    exits_long[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zi) <= umbral_salida or bars_held >= max_hold:
                    exits_short[i] = True
                    position = 0
                    bars_held = 0

    entradas_largo = pd.Series(entries_long, index=index)
    salidas_largo = pd.Series(exits_long, index=index)
    entradas_corto = pd.Series(entries_short, index=index)
    salidas_corto = pd.Series(exits_short, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto