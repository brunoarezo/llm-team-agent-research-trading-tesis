import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_retorno": (5, 40, "int"),
    "ventana_z": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana_retorno, ventana_z, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno logarítmico acumulado de N barras cerradas (sin usar la barra futura)
    cum_a = log_a - log_a.shift(ventana_retorno)
    cum_b = log_b - log_b.shift(ventana_retorno)

    spread = cum_a - cum_b

    spread_mean = spread.rolling(ventana_z).mean()
    spread_std = spread.rolling(ventana_z).std()

    zscore = (spread - spread_mean) / spread_std

    df = pd.DataFrame(
        {
            "cum_a": cum_a,
            "cum_b": cum_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=close_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana_retorno, ventana_z, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana_retorno, ventana_z, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            if position == 1:
                if abs(zi) < z_exit or bars_in_position >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_position = 0
            elif position == -1:
                if abs(zi) < z_exit or bars_in_position >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short