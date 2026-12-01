import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (4, 12, "int"),
    "hold_bars": (6, 20, "int"),
    "vol_window": (50, 150, "int"),
    "stop_mult": (0.8, 2.5, "float"),
}


def indicators(df, lookback_bars, hold_bars, vol_window, stop_mult):
    close = df["close"]

    # Retorno de las ultimas lookback_bars barras (semana previa incompleta)
    past_return = close / close.shift(lookback_bars) - 1.0

    # Volatilidad de retornos de 4h, ventana movil (solo pasado)
    ret_4h = close.pct_change()
    vol_4h = ret_4h.rolling(vol_window, min_periods=vol_window).std()

    is_monday = df.index.dayofweek == 0

    out = pd.DataFrame(index=df.index)
    out["past_return"] = past_return
    out["vol_4h"] = vol_4h
    out["is_monday"] = is_monday.astype(int)
    out["is_monday_first_bar"] = (
        is_monday & (~pd.Series(is_monday, index=df.index).shift(1).fillna(False).astype(bool))
    ).astype(int)
    return out


def generate_signals(df, lookback_bars, hold_bars, vol_window, stop_mult):
    close = df["close"]
    ind = indicators(df, lookback_bars, hold_bars, vol_window, stop_mult)

    is_monday = df.index.dayofweek == 0
    is_monday_series = pd.Series(is_monday, index=df.index)
    # primera barra cerrada del lunes: es lunes y la barra anterior no lo era
    first_monday_bar = is_monday_series & (~is_monday_series.shift(1).fillna(False).astype(bool))

    weak_prior_week = ind["past_return"] < 0.0

    entries = (first_monday_bar & weak_prior_week).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    bars_since_entry = None
    vol_arr = ind["vol_4h"].values
    close_arr = close.values
    entries_arr = entries.values

    for i in range(n):
        if bars_since_entry is not None:
            bars_since_entry += 1
            time_exit = bars_since_entry >= hold_bars
            vol_i = vol_arr[i]
            stop_exit = False
            if not np.isnan(vol_i) and not np.isnan(entry_price):
                threshold = entry_price + stop_mult * vol_i * entry_price
                if close_arr[i] > threshold:
                    stop_exit = True
            if time_exit or stop_exit:
                exits.iloc[i] = True
                bars_since_entry = None
                entry_price = np.nan

        if entries_arr[i] and bars_since_entry is None:
            entry_price = close_arr[i]
            bars_since_entry = 0

    return entries, exits