import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entrada": (10, 80, "int"),
    "n_salida": (5, 60, "int"),
    "n_vol": (5, 40, "int"),
    "k_vol": (1.0, 3.0, "float"),
    "atr_stop": (1.0, 6.0, "float"),
}


def indicators(df, n_entrada, n_salida, n_vol, k_vol, atr_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de las n_entrada barras CERRADAS anteriores
    entry_channel_high = high.rolling(n_entrada).max().shift(1)

    # Canal de salida: mínimo de las n_salida barras CERRADAS anteriores
    exit_channel_low = low.rolling(n_salida).min().shift(1)

    # Participación: mediana móvil del volumen y ratio respecto a ella
    vol_median = volume.rolling(n_vol).median()
    volume_ratio = volume / vol_median

    # ATR(n_vol) causal (true range con cierre previo, media móvil)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_vol).mean()

    out = pd.DataFrame(
        {
            "entry_channel_high": entry_channel_high,
            "exit_channel_low": exit_channel_low,
            "vol_median": vol_median,
            "volume_ratio": volume_ratio,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_salida, n_vol, k_vol, atr_stop):
    ind = indicators(df, n_entrada, n_salida, n_vol, k_vol, atr_stop)

    close = df["close"]
    high = df["high"]

    breakout = close > ind["entry_channel_high"]
    vol_confirm = ind["volume_ratio"] > k_vol
    entry_signal_raw = (breakout & vol_confirm).fillna(False).to_numpy()

    channel_exit_raw = (close < ind["exit_channel_low"]).fillna(False).to_numpy()

    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_trade = False
    trade_high = -np.inf

    for i in range(n):
        if not in_trade:
            if entry_signal_raw[i]:
                entries.iloc[i] = True
                in_trade = True
                trade_high = high_vals[i]
        else:
            if high_vals[i] > trade_high:
                trade_high = high_vals[i]

            atr_i = atr_vals[i]
            stop_hit = False
            if not math.isnan(atr_i):
                stop_hit = close_vals[i] < (trade_high - atr_stop * atr_i)

            if channel_exit_raw[i] or stop_hit:
                exits.iloc[i] = True
                in_trade = False
                trade_high = -np.inf

    return entries, exits