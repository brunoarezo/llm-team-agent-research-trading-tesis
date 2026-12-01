import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 60, "int"),
    "m": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n, m, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-retorno acumulado sobre n barras para cada pata (usa solo pasado, shift positivo)
    log_ret_a = np.log(close_a) - np.log(close_a.shift(n))
    log_ret_b = np.log(close_b) - np.log(close_b.shift(n))

    # Diferencial de retornos acumulados entre usdcad y usdchf
    diff = log_ret_a - log_ret_b

    # Media y desviación móviles del diferencial (ventana intermedia m, causales)
    mean_diff = diff.rolling(window=m, min_periods=m).mean()
    std_diff = diff.rolling(window=m, min_periods=m).std(ddof=0)

    zscore = (diff - mean_diff) / std_diff

    out = pd.DataFrame(
        {
            "log_ret_a": log_ret_a,
            "log_ret_b": log_ret_b,
            "diff": diff,
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n, m, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n, m, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    long_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    z_values = z.to_numpy()
    n_bars = len(z_values)

    position = 0  # 0 = plano, 1 = largo spread (comprar usdcad/vender usdchf), -1 = corto spread
    bars_in_pos = 0

    for i in range(n_bars):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits