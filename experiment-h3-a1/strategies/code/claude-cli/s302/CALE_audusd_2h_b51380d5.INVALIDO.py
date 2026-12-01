import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "trend_win": (10, 80, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_win": (3, 20, "int"),
    "mom_win": (2, 6, "int"),
}


def indicators(df, hora_entrada, trend_win, hold_bars, stop_win, mom_win):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(trend_win, min_periods=trend_win).mean()

    # Retorno acumulado de las 'mom_win' barras cerradas previas a la actual
    # (usa shift(1) para que la barra actual no se incluya)
    prev_close = close.shift(1)
    ret_momentum = prev_close.pct_change(mom_win - 1)

    is_wednesday = pd.Series(df.index.dayofweek == 2, index=df.index)
    is_entry_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)

    stop_level = low.shift(1).rolling(stop_win, min_periods=stop_win).min()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["ret_momentum"] = ret_momentum
    out["is_wednesday"] = is_wednesday
    out["is_entry_hour"] = is_entry_hour
    out["stop_level"] = stop_level
    return out


def generate_signals(df, hora_entrada, trend_win, hold_bars, stop_win, mom_win):
    close = df["close"]
    ind = indicators(df, hora_entrada, trend_win, hold_bars, stop_win, mom_win)

    weakness = ind["ret_momentum"] < 0
    above_trend = close > ind["sma_trend"]

    entries = (
        ind["is_wednesday"]
        & ind["is_entry_hour"]
        & weakness
        & above_trend
    ).fillna(False)

    entries = entries & ind["sma_trend"].notna() & ind["ret_momentum"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    stop_arr = ind["stop_level"].to_numpy()
    low_arr = df["low"].to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        stop_val = stop_arr[i]

        if not np.isnan(stop_val):
            hit_stop = None
            end = min(target, n - 1)
            for j in range(i + 1, end + 1):
                if low_arr[j] < stop_val:
                    hit_stop = j
                    break
            if hit_stop is not None:
                exits.iloc[hit_stop] = True
                continue

        if target < n:
            exits.iloc[target] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits