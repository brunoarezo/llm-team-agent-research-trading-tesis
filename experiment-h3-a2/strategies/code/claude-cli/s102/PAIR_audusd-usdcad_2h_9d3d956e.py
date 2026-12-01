import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "entry_k": (0.5, 3.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, entry_k, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    a = np.log(close_a)
    b = -np.log(close_b)

    # Retorno acumulado en las ultimas 'lookback' barras (no nivel, evita ancla no estacionaria)
    a_ret = a - a.shift(lookback)
    b_ret = b - b.shift(lookback)
    spread = a_ret - b_ret

    # Volatilidad realizada del spread: desviacion de sus cambios barra a barra
    d_spread = spread.diff()
    vol = d_spread.rolling(window=lookback, min_periods=lookback).std()

    band = entry_k * vol * math.sqrt(lookback)

    out = pd.DataFrame(index=idx)
    out["a_ret"] = a_ret
    out["b_ret"] = b_ret
    out["spread"] = spread
    out["vol"] = vol
    out["band"] = band
    out["upper"] = band
    out["lower"] = -band
    return out


def generate_signals(df_a, df_b, lookback, entry_k, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_k, hold_max)
    idx = ind.index
    s = ind["spread"].values
    band = ind["band"].values
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        si = s[i]
        bi = band[i]
        valid = not (np.isnan(si) or np.isnan(bi))

        if position == 0:
            if valid:
                if si < -bi:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif si > bi:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            crossed_zero = False
            if valid:
                if position == 1 and si >= 0.0:
                    crossed_zero = True
                elif position == -1 and si <= 0.0:
                    crossed_zero = True
            timed_out = bars_in_pos >= hold_max

            if crossed_zero or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short