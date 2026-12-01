import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (5, 10, "int"),
    "hora_fin": (11, 16, "int"),
    "umbral_ret": (0.2, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_ini, hora_fin, umbral_ret, n_atr, hold_bars):
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    in_window = (hour >= hora_ini) & (hour <= hora_fin)
    is_window_end = (hour == hora_fin)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # precio de apertura del tramo europeo, propagado dentro del mismo dia (causal)
    win_open = open_.where(hour == hora_ini)
    win_open = win_open.groupby(date).ffill()

    # minimo acumulado del tramo europeo dentro del mismo dia (causal)
    win_low_running = low.where(in_window)
    win_low = win_low_running.groupby(date).cummin()

    session_change = close - win_open

    out = pd.DataFrame(index=df.index)
    out["session_change"] = session_change.where(is_window_end)
    out["session_low"] = win_low.where(is_window_end)
    out["atr"] = atr.where(is_window_end)
    out["threshold"] = umbral_ret * out["atr"]
    return out


def generate_signals(df, hora_ini, hora_fin, umbral_ret, n_atr, hold_bars):
    ind = indicators(df, hora_ini, hora_fin, umbral_ret, n_atr, hold_bars)

    hour = pd.Series(df.index.hour, index=df.index)
    is_window_end = (hour == hora_fin)

    setup = (
        is_window_end
        & (ind["session_change"] > ind["threshold"])
        & ind["threshold"].notna()
    )

    # la barra de cierre del tramo europeo ya esta completa cuando esto se evalua;
    # la entrada se ejecuta en la primera barra siguiente
    entries = setup.shift(1).fillna(False).astype(bool)

    # ultimo minimo de tramo europeo conocido, propagado hacia adelante (causal)
    session_low_known = ind["session_low"].where(is_window_end).ffill()

    close_arr = df["close"].to_numpy()
    low_ref_arr = session_low_known.to_numpy()
    entries_arr = entries.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    trade_low_ref = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = (not np.isnan(trade_low_ref)) and (close_arr[i] < trade_low_ref)
            time_out = bars_in_trade >= hold_bars
            if hit_stop or time_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                trade_low_ref = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            trade_low_ref = low_ref_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits