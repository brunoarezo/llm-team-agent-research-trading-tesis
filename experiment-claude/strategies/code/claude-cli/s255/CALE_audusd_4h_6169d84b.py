import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "lookback": (2, 12, "int"),
    "hold_bars": (2, 18, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, entry_dow, lookback, hold_bars, tp_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las 'lookback' barras previas (usando solo cierres pasados)
    cum_return = close.shift(1) / close.shift(1 + lookback) - 1.0

    # ATR de atr_period barras, calculado con datos ya cerrados (shift(1) al final del uso)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    # Día de la semana de cada barra (0=lunes)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["dow"] = dow
    return out


def generate_signals(df, entry_dow, lookback, hold_bars, tp_atr, atr_period):
    ind = indicators(df, entry_dow, lookback, hold_bars, tp_atr, atr_period)

    close = df["close"]
    n = len(df)

    is_target_dow = ind["dow"] == entry_dow
    # Primera barra del día objetivo: la barra anterior no es del mismo día objetivo
    is_first_bar_of_day = is_target_dow & (ind["dow"].shift(1) != entry_dow)

    weakness = ind["cum_return"] < 0.0

    entries = (is_first_bar_of_day & weakness).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr_prev"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    tp_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_tp = False
            if not np.isnan(tp_level):
                cum_ret_from_entry = close_arr[i] / entry_price - 1.0
                if cum_ret_from_entry >= tp_level:
                    hit_tp = True
            if bars_held >= hold_bars or hit_tp:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                tp_level = np.nan
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            atr_val = atr_arr[i]
            if np.isnan(atr_val) or entry_price == 0:
                tp_level = np.nan
            else:
                tp_level = tp_atr * (atr_val / entry_price)

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits