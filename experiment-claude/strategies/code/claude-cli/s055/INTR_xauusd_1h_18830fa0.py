import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 40, "int"),
    "close_pos_thresh": (0.55, 0.85, "float"),
    "hold_bars": (2, 12, "int"),
    "vol_ma_len": (10, 60, "int"),
}


def indicators(df, lookback, close_pos_thresh, hold_bars, vol_ma_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_roll_max = volume.rolling(lookback, min_periods=lookback).max()
    is_vol_peak = volume >= vol_roll_max

    vol_ma = volume.rolling(vol_ma_len, min_periods=vol_ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["vol_roll_max"] = vol_roll_max
    out["is_vol_peak"] = is_vol_peak.astype(float)
    out["vol_ma"] = vol_ma
    out["signal_bar_low"] = low
    return out


def generate_signals(df, lookback, close_pos_thresh, hold_bars, vol_ma_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_roll_max = volume.rolling(lookback, min_periods=lookback).max()
    is_vol_peak = volume >= vol_roll_max
    vol_ma = volume.rolling(vol_ma_len, min_periods=vol_ma_len).mean()

    # Barra señal: máximo volumen de tics de la ventana + cierre en tercio superior
    # + volumen por encima de su media reciente (evita falsos "máximos" en mercados planos)
    signal_bar = is_vol_peak & (close_pos >= close_pos_thresh) & (volume > vol_ma)
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if isinstance(df.index, pd.DatetimeIndex):
        session_id = df.index.normalize()
    else:
        session_id = pd.Series(np.arange(n) // 1, index=df.index)

    in_position = False
    entry_bar_idx = -1
    stop_level = np.nan
    traded_session = None

    sig_vals = signal_bar.values
    open_vals = df["open"].values
    close_vals = close.values
    low_vals = low.values
    idx = df.index

    for i in range(n):
        current_session = session_id[i]

        if in_position:
            bars_held = i - entry_bar_idx
            stop_hit = close_vals[i] < stop_level
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False

        # Comprobar entrada en la barra siguiente a una señal (usa señal de i-1)
        if not in_position and i >= 1 and sig_vals[i - 1]:
            if traded_session != current_session:
                entries.iloc[i] = True
                in_position = True
                entry_bar_idx = i
                stop_level = low_vals[i - 1]
                traded_session = current_session

    return entries, exits