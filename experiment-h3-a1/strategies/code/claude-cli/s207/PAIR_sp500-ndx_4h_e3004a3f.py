import pandas as pd
import numpy as np

# Instrumentos: df_a = sp500, df_b = ndx
# Señales sobre el SPREAD: "largo" = comprar sp500 y vender ndx (spread barato,
# sp500 hundido frente a ndx). "corto" = vender sp500 y comprar ndx (spread caro).

PARAM_SPACE = {
    "lookback": (60, 750, "int"),     # anclaje largo (varios meses en barras de 4h)
    "z_entry": (1.0, 3.0, "float"),   # umbral de dislocación para entrar
    "z_exit": (0.0, 1.5, "float"),    # umbral de reversión para salir
    "hold_max": (10, 300, "int"),     # barras máximas en posición
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(window=lookback, min_periods=lookback).std()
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


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_values = z.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_values[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short