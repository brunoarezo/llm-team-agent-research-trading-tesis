import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_n": (10, 60, "int"),
    "salida_n": (5, 40, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, ma_n, salida_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low = low.rolling(salida_n).min().shift(1)

    ma = close.rolling(ma_n).mean()
    ma_slope = ma - ma.shift(ma_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["atr"] = atr
    return out


def generate_signals(df, donchian_n, ma_n, salida_n, atr_mult):
    close = df["close"]

    ind = indicators(df, donchian_n, ma_n, salida_n, atr_mult)
    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    ma = ind["ma"]
    ma_slope = ind["ma_slope"]
    atr = ind["atr"]

    entries = (close > donchian_high) & (close > ma) & (ma_slope > 0)
    entries = entries.fillna(False)

    exit_channel = close < donchian_low
    exit_channel = exit_channel.fillna(False)

    # Stop de seguimiento: máximo alcanzado desde la entrada menos atr_mult * ATR,
    # calculado solo con información pasada/actual (sin lookahead), reiniciado en
    # cada nueva entrada mediante acumulación causal por segmentos.
    n = len(df)
    running_max = np.full(n, np.nan)
    trailing_stop_hit = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values

    in_position = False
    peak = -np.inf

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                peak = close_vals[i]
        else:
            if close_vals[i] > peak:
                peak = close_vals[i]
            running_max[i] = peak
            if not np.isnan(atr_vals[i]):
                stop_level = peak - atr_mult * atr_vals[i]
                if close_vals[i] < stop_level:
                    trailing_stop_hit[i] = True
                    in_position = False
                    peak = -np.inf
            if entries_vals[i] and not in_position:
                # re-entrada en la misma barra tras cierre por stop no aplica aquí
                pass

    trailing_exit = pd.Series(trailing_stop_hit, index=df.index)

    exits = exit_channel | trailing_exit

    return entries, exits