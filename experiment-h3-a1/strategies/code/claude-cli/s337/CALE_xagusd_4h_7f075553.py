import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (5, 30, "int"),
    "hold_bars": (2, 15, "int"),
    "weekday_entry": (0, 4, "int"),
    "lookback_fri": (1, 6, "int"),
}


def indicators(df, ma_period, hold_bars, weekday_entry, lookback_fri):
    close = df["close"]
    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # retorno acumulado desde 'lookback_fri' barras atrás hasta la barra actual,
    # usado para capturar el retorno del cierre semanal previo (viernes)
    ret_lookback = close.pct_change(lookback_fri)

    dist_to_ma = (close - ma) / ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["weekday"] = weekday
    out["ret_lookback"] = ret_lookback
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, ma_period, hold_bars, weekday_entry, lookback_fri):
    ind = indicators(df, ma_period, hold_bars, weekday_entry, lookback_fri)

    close = df["close"]
    ma = ind["ma"]
    weekday = ind["weekday"]
    ret_lookback = ind["ret_lookback"]

    is_target_day = weekday == weekday_entry
    fri_return_negative = ret_lookback < 0
    below_ma = close < ma

    valid = ma.notna() & ret_lookback.notna()

    raw_entry = is_target_day & fri_return_negative & below_ma & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            close_above_ma = (not np.isnan(ma.iloc[i])) and (close.iloc[i] > ma.iloc[i])
            if bars_held >= hold_bars or close_above_ma:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits