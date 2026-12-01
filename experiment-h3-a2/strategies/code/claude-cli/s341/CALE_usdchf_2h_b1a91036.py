import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 12, "int"),
    "filt_len": (10, 60, "int"),
    "hold_bars": (3, 20, "int"),
    "exit_k": (0.5, 3.0, "float"),
}


def indicators(df, entry_hour, filt_len, hold_bars, exit_k):
    close = df["close"]

    sma = close.rolling(filt_len, min_periods=filt_len).mean()

    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    is_friday = dow == 4

    # último close de cada viernes, propagado hacia adelante hasta el siguiente viernes
    friday_close = close.where(is_friday).ffill()
    # valor del viernes anterior (antes del viernes actual): toma el último valor
    # distinto, usando shift tras detectar cambios de viernes
    friday_id = is_friday.cumsum()
    # close del viernes previo al actual tramo: desplazamos friday_close por grupo
    prev_friday_close = friday_close.groupby(friday_id).transform("first").shift(1)
    prev_friday_close = prev_friday_close.ffill()

    week_return_negative = (friday_close < prev_friday_close).astype(float)

    out = pd.DataFrame(index=idx)
    out["sma"] = sma
    out["atr"] = atr
    out["friday_close"] = friday_close
    out["prev_friday_close"] = prev_friday_close
    out["week_return_negative"] = week_return_negative
    out["dow"] = dow.values
    out["hour"] = hour.values
    out["exit_level"] = sma + exit_k * atr
    return out


def generate_signals(df, entry_hour, filt_len, hold_bars, exit_k):
    close = df["close"]
    ind = indicators(df, entry_hour, filt_len, hold_bars, exit_k)

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_mon_tue = dow.isin([0, 1])
    hour_ok = hour >= entry_hour

    week_neg = ind["week_return_negative"].fillna(0).astype(bool)
    below_sma = close < ind["sma"]

    valid_data = ind["sma"].notna() & ind["prev_friday_close"].notna()

    entry_condition = is_mon_tue & hour_ok & (week_neg | below_sma) & valid_data

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    exit_level = ind["exit_level"]

    in_position = False
    bars_since_entry = 0

    entry_cond_arr = entry_condition.to_numpy()
    close_arr = close.to_numpy()
    exit_level_arr = exit_level.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            exit_now = False
            if bars_since_entry >= hold_bars:
                exit_now = True
            elif not np.isnan(exit_level_arr[i]) and close_arr[i] > exit_level_arr[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits