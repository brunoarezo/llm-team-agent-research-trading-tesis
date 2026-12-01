import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lb": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.05, 1.0, "float"),
    "max_bars": (10, 200, "int"),
}


def indicators(df_a, df_b, lb, z_in, z_out, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    cum_a = ret_a.rolling(lb).sum()
    cum_b = ret_b.rolling(lb).sum()

    spread = cum_a - cum_b

    mean = spread.rolling(lb).mean()
    std = spread.rolling(lb).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cum_a"] = cum_a
    out["cum_b"] = cum_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lb, z_in, z_out, max_bars):
    ind = indicators(df_a, df_b, lb, z_in, z_out, max_bars)
    z = ind["zscore"]

    n = len(z)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread.
    position = 0
    bars_in_trade = 0
    # Bloqueo de reentrada inmediata: True mientras el z-score no haya
    # cruzado el cero desde el cierre de la última operación.
    blocked_dir = 0  # 1 = bloqueada reentrada larga, -1 = bloqueada reentrada corta

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        # Liberar bloqueo de reentrada cuando el z-score cruza el cero.
        if blocked_dir == 1 and zi >= 0:
            blocked_dir = 0
        elif blocked_dir == -1 and zi <= 0:
            blocked_dir = 0

        if position == 0:
            if zi < -z_in and blocked_dir != 1:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > z_in and blocked_dir != -1:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if zi >= -z_out or bars_in_trade >= max_bars:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
                blocked_dir = 1
        elif position == -1:
            bars_in_trade += 1
            if zi <= z_out or bars_in_trade >= max_bars:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0
                blocked_dir = -1

    return entries_long, exits_long, entries_short, exits_short