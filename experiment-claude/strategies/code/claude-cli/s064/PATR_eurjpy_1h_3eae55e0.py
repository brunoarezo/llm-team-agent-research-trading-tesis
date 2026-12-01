import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (2, 8, "int"),
    "range_lookback": (10, 40, "int"),
    "range_mult": (0.5, 1.5, "float"),
    "min_ret": (-0.0015, 0.0015, "float"),
}


def indicators(df, hold_bars, range_lookback, range_mult, min_ret):
    # Barra de referencia: 00:00 UTC (tramo previo al fixing de Tokio, 00:55 UTC),
    # solo en días hábiles. Al ser la barra 1h de las 00:00, en el momento de su
    # cierre (01:00 UTC) ya está completamente formada -> no hay look-ahead.
    is_pre = (df.index.hour == 0) & (df.index.dayofweek < 5)
    is_pre = pd.Series(is_pre, index=df.index)

    ret_pre_full = (df["close"] - df["open"]) / df["open"]
    rango_pre_full = df["high"] - df["low"]

    # Mediana del rango de las últimas `range_lookback` barras de las 00:00 UTC,
    # excluyendo la barra actual (shift(1) antes del rolling) para no usar
    # información futura ni la propia barra en su propio umbral.
    sub_rango = rango_pre_full[is_pre]
    rango_med_sub = (
        sub_rango.shift(1)
        .rolling(window=range_lookback, min_periods=range_lookback)
        .median()
    )
    rango_med_full = rango_med_sub.reindex(df.index)

    ret_pre = ret_pre_full.where(is_pre)
    rango_pre = rango_pre_full.where(is_pre)
    rango_med = rango_med_full.where(is_pre)

    out = pd.DataFrame(
        {
            "is_pre": is_pre.astype(float),
            "ret_pre": ret_pre,
            "rango_pre": rango_pre,
            "rango_med": rango_med,
            "rango_umbral": rango_med * range_mult,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hold_bars, range_lookback, range_mult, min_ret):
    ind = indicators(df, hold_bars, range_lookback, range_mult, min_ret)

    is_pre = ind["is_pre"] > 0.5
    setup = (
        is_pre
        & ind["rango_med"].notna()
        & (ind["ret_pre"] > min_ret)
        & (ind["rango_pre"] > ind["rango_umbral"])
    )
    setup = setup.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    closes = df["close"].values
    lows = df["low"].values

    position_open = False
    entry_low = None
    bars_held = 0

    for i in range(n):
        exited_this_bar = False

        if position_open:
            bars_held += 1
            if closes[i] < entry_low:
                exits.iloc[i] = True
                position_open = False
                exited_this_bar = True
            elif bars_held >= hold_bars:
                exits.iloc[i] = True
                position_open = False
                exited_this_bar = True

        if (not position_open) and (not exited_this_bar) and setup.iloc[i]:
            entries.iloc[i] = True
            position_open = True
            entry_low = lows[i]
            bars_held = 0

    return entries, exits