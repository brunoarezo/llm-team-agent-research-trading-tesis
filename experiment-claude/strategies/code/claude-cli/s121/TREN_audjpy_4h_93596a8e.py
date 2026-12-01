import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),      # lookback del canal Donchian de ruptura (entrada)
    "ma_n": (10, 60, "int"),       # periodo de la media móvil de pendiente (filtro de tendencia estructural)
    "exit_n": (5, 40, "int"),      # lookback del canal de salida (mínimo reciente)
    "atr_n": (7, 30, "int"),       # periodo del ATR para el stop
    "atr_mult": (1.5, 5.0, "float"),  # múltiplo de ATR para el stop desde el máximo de la operación
}


def indicators(df, don_n, ma_n, exit_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal Donchian de entrada: máximo de las don_n barras previas, excluyendo la actual
    donchian_high = high.rolling(don_n).max().shift(1)
    # Canal de salida: mínimo de las exit_n barras previas, excluyendo la actual
    donchian_low = low.rolling(exit_n).min().shift(1)

    # Media móvil y su valor ma_n/2 barras atrás para medir pendiente
    ma = close.rolling(ma_n).mean()
    slope_lag = max(1, ma_n // 2)
    ma_ref = ma.shift(slope_lag)
    ma_slope = ma - ma_ref

    # ATR (True Range causal + media móvil)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["ma_slope"] = ma_slope
    out["atr"] = atr
    return out


def generate_signals(df, don_n, ma_n, exit_n, atr_n, atr_mult):
    ind = indicators(df, don_n, ma_n, exit_n, atr_n, atr_mult)
    close = df["close"]
    n = len(df)

    breakout_up = (close > ind["donchian_high"]).fillna(False)
    slope_positive = (ind["ma_slope"] > 0).fillna(False)
    entry_signal = (breakout_up & slope_positive).to_numpy()

    breakdown = (close < ind["donchian_low"]).fillna(False).to_numpy()
    slope_lost = (ind["ma_slope"] <= 0).fillna(False).to_numpy()

    atr_arr = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    running_max = -np.inf

    for i in range(n):
        price = close_vals[i]

        if in_position:
            if price > running_max:
                running_max = price
            atr_i = atr_arr[i]
            atr_stop_hit = (not np.isnan(atr_i)) and (
                price <= running_max - atr_mult * atr_i
            )
            channel_exit = breakdown[i]
            slope_exit = slope_lost[i]

            if atr_stop_hit or channel_exit or slope_exit:
                exits_arr[i] = True
                in_position = False
                running_max = -np.inf
                continue

        if not in_position and entry_signal[i]:
            entries_arr[i] = True
            in_position = True
            running_max = price

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits