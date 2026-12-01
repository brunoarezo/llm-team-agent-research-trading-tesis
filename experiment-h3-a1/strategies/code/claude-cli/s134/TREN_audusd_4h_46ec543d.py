import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_in": (20, 80, "int"),
    "don_out": (5, 40, "int"),
    "trend_n": (20, 100, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, don_in, don_out, trend_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las don_in barras previas, excluyendo la actual.
    donchian_high_in = high.rolling(don_in).max().shift(1)

    # Canal de salida: mínimo de las don_out barras previas, excluyendo la actual.
    donchian_low_out = low.rolling(don_out).min().shift(1)

    # Filtro de régimen: media móvil de trend_n barras (incluye el cierre actual, es causal).
    trend_ma = close.rolling(trend_n).mean()

    # ATR de 14 barras (True Range causal).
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

    # Distancia de stop en precio, expuesta como valor continuo dependiente de atr_mult.
    stop_distance = atr * atr_mult

    return pd.DataFrame(
        {
            "donchian_high_in": donchian_high_in,
            "donchian_low_out": donchian_low_out,
            "trend_ma": trend_ma,
            "atr": atr,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )


def generate_signals(df, don_in, don_out, trend_n, atr_mult):
    ind = indicators(df, don_in, don_out, trend_n, atr_mult)
    close = df["close"]

    donchian_high_in = ind["donchian_high_in"]
    donchian_low_out = ind["donchian_low_out"]
    trend_ma = ind["trend_ma"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    for i in range(len(df)):
        c = close.iloc[i]

        if not in_position:
            hi_in = donchian_high_in.iloc[i]
            ma = trend_ma.iloc[i]
            cond_entry = (
                not pd.isna(hi_in)
                and not pd.isna(ma)
                and c > hi_in
                and c > ma
            )
            if cond_entry:
                entries.iloc[i] = True
                in_position = True
                entry_price = c
        else:
            lo_out = donchian_low_out.iloc[i]
            a = atr.iloc[i]

            cond_channel_exit = not pd.isna(lo_out) and c < lo_out
            cond_stop = not pd.isna(a) and c <= entry_price - atr_mult * a

            if cond_channel_exit or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan

    return entries, exits