import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 8, "int"),
    "day_set": (1, 3, "int"),      # 1 = mar-jue, 2 = lun-jue, 3 = lun-vie
    "hold_bars": (1, 4, "int"),
    "ma_len": (60, 250, "int"),
    "drop_cap": (1.0, 2.5, "float"),
}


def _day_mask(dow, day_set):
    # dow: Series de día de semana (0=lunes ... 6=domingo)
    if day_set == 1:
        allowed = {1, 2, 3}          # martes-jueves
    elif day_set == 2:
        allowed = {0, 1, 2, 3}       # lunes-jueves
    else:
        allowed = {0, 1, 2, 3, 4}    # lunes-viernes
    return dow.isin(allowed)


def indicators(df, entry_hour, day_set, hold_bars, ma_len, drop_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    # SMA evaluada hasta la barra anterior (sin usar el cierre actual)
    sma_prev = sma.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    # Caída de la barra previa en términos de ATR: (open_prev - close_prev)/ATR_prev
    prev_open = open_.shift(1)
    drop_atr = (prev_open - prev_close) / atr_prev.replace(0, np.nan)

    hour = df.index.hour
    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)
    is_valid_day = _day_mask(dow, day_set)

    out = pd.DataFrame(index=df.index)
    out["sma_prev"] = sma_prev
    out["atr_prev"] = atr_prev
    out["drop_atr_prev_bar"] = drop_atr
    out["close_above_sma"] = close > sma_prev
    out["is_entry_hour"] = is_entry_hour
    out["is_valid_day"] = is_valid_day
    return out


def generate_signals(df, entry_hour, day_set, hold_bars, ma_len, drop_cap):
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    ind = indicators(df, entry_hour, day_set, hold_bars, ma_len, drop_cap)

    hour = df.index.hour
    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)
    is_valid_day = _day_mask(dow, day_set)

    close_above_sma = close > ind["sma_prev"]

    drop_ok = ind["drop_atr_prev_bar"] <= drop_cap
    drop_ok = drop_ok.fillna(False) | ind["drop_atr_prev_bar"].isna()
    # Si no hay ATR disponible todavía (arranque de la serie), no filtrar por drop_cap
    # pero sí exigir que las demás condiciones estén completas.

    base_condition = is_entry_hour & is_valid_day & close_above_sma.fillna(False)
    raw_entry = base_condition & drop_ok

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
            sma_exit = close.iloc[i] < ind["sma_prev"].iloc[i] if not pd.isna(ind["sma_prev"].iloc[i]) else False
            time_exit = bars_held >= hold_bars
            if sma_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits