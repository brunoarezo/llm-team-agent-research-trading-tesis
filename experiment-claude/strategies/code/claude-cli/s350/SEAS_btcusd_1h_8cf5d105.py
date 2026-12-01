import pandas as pd
import numpy as np

PARAM_SPACE = {
    "regime_len": (10, 60, "int"),
    "hold_bars": (12, 60, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_len": (5, 30, "int"),
}


def indicators(df, regime_len, hold_bars, stop_atr, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_regime = close.rolling(regime_len, min_periods=regime_len).mean()
    regime_ok = close > sma_regime

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    dow = df.index.dayofweek  # Monday=0 ... Sunday=6
    dow = pd.Series(dow, index=df.index)
    is_saturday = dow == 5
    is_sunday = dow == 6
    is_friday = dow == 4

    # barra siguiente pertenece al fin de semana: viernes (le sigue sabado)
    # o la barra actual ya es sabado (domingo cuenta como "ya en tramo")
    next_bar_is_weekend_start = is_friday
    already_in_weekend = is_saturday

    weekend_entry_window = (next_bar_is_weekend_start | already_in_weekend).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma_regime"] = sma_regime
    out["regime_ok"] = regime_ok.astype(int)
    out["atr"] = atr
    out["dow"] = dow
    out["is_saturday"] = is_saturday.astype(int)
    out["is_sunday"] = is_sunday.astype(int)
    out["is_friday"] = is_friday.astype(int)
    out["weekend_entry_window"] = weekend_entry_window
    return out


def generate_signals(df, regime_len, hold_bars, stop_atr, atr_len):
    close = df["close"]
    ind = indicators(df, regime_len, hold_bars, stop_atr, atr_len)

    regime_ok = ind["regime_ok"] == 1
    weekend_entry_window = ind["weekend_entry_window"] == 1
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_regime = ind["sma_regime"].notna()
    valid_atr = atr.notna()

    eligible = weekend_entry_window & regime_ok & valid_regime & valid_atr

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    eligible_vals = eligible.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                # permitir reentrada en la misma barra si sigue elegible
                if eligible_vals[i]:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = close_vals[i]
                    entry_atr = atr.iloc[i]
            continue

        if eligible_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            entry_atr = atr.iloc[i]

    # cierre forzado de posicion abierta al final de la serie
    if in_position and n > 0:
        exits.iloc[-1] = True

    return entries, exits