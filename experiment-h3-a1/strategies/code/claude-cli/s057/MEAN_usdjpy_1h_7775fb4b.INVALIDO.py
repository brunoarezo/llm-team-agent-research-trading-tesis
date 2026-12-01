import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "ma_period": (10, 100, "int"),
    "k_in": (0.3, 3.0, "float"),
    "k_stop": (0.5, 3.0, "float"),
    "hold_bars": (3, 24, "int"),
}

# Bloque horario fijo (se asume índice en UTC) que representa la ventana
# matinal de Tokio alrededor del fixing de las 9:55 JST (~00:55 UTC).
_TOKYO_HOURS = (0, 1, 2, 3)
_TOKYO_END_HOUR = _TOKYO_HOURS[-1]
# Cierre aproximado de la sesión europea (Londres): límite máximo de permanencia.
_EURO_SESSION_END_HOUR = 16
# Nº de sesiones usadas como referencia para el filtro de decil de volumen.
_VOL_LOOKBACK_SESSIONS = 20


def _session_day(index):
    return index.normalize()


def _compute_window_fields(df):
    hour = df.index.hour
    day = _session_day(df.index)

    in_window = pd.Series(np.isin(hour, _TOKYO_HOURS), index=df.index)
    is_window_end = pd.Series(hour == _TOKYO_END_HOUR, index=df.index)

    open_masked = df["open"].where(in_window)
    window_open = open_masked.groupby(day).ffill()

    vol_masked = df["volume"].where(in_window, 0.0)
    window_volume = vol_masked.groupby(day).cumsum()

    window_return = (df["close"] - window_open) / window_open

    return window_open, window_return, window_volume, is_window_end, day, hour


def indicators(df, atr_period, ma_period, k_in, k_stop, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    window_open, window_return, window_volume, is_window_end, day, hour = _compute_window_fields(df)

    we_volume = window_volume[is_window_end]
    vol_thresh_sub = we_volume.rolling(_VOL_LOOKBACK_SESSIONS, min_periods=3).quantile(0.9)
    vol_decile_thresh = pd.Series(np.nan, index=df.index)
    vol_decile_thresh.loc[vol_thresh_sub.index] = vol_thresh_sub.values

    drop_magnitude = (window_open - close).where(is_window_end)
    atr_at_window_end = atr.where(is_window_end)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["window_open"] = window_open
    out["window_return"] = window_return.where(is_window_end)
    out["window_volume"] = window_volume.where(is_window_end)
    out["vol_decile_thresh"] = vol_decile_thresh
    out["drop_magnitude"] = drop_magnitude
    out["atr_at_window_end"] = atr_at_window_end
    out["is_window_end"] = is_window_end.astype(float)
    return out


def generate_signals(df, atr_period, ma_period, k_in, k_stop, hold_bars):
    ind = indicators(df, atr_period, ma_period, k_in, k_stop, hold_bars)

    close = df["close"].to_numpy()
    hour = df.index.hour.to_numpy()
    day = _session_day(df.index)

    atr = ind["atr"].to_numpy()
    ma = ind["ma"].to_numpy()
    window_open = ind["window_open"].to_numpy()
    is_window_end = ind["is_window_end"].to_numpy() > 0.5
    drop_magnitude = ind["drop_magnitude"].to_numpy()
    vol_thresh = ind["vol_decile_thresh"].fillna(np.inf).to_numpy()
    window_volume = ind["window_volume"].to_numpy()

    n = len(df)

    # (a) caída anómala dentro de la ventana de Tokio respecto al ATR reciente
    cond_a = (
        is_window_end
        & ~np.isnan(drop_magnitude)
        & ~np.isnan(atr)
        & (drop_magnitude > k_in * atr)
    )
    # (b) no está en liquidación de carry: precio por encima de la media móvil
    cond_b = ~np.isnan(ma) & (close > ma)
    # (c) el volumen de la ventana no está en el decil superior de sesiones recientes
    cond_c = window_volume < vol_thresh

    entries_raw = cond_a & cond_b & cond_c

    idx_arr = np.arange(n)
    euro_mask = hour <= _EURO_SESSION_END_HOUR
    euro_idx_masked = np.where(euro_mask, idx_arr, -1)
    day_key = day.to_numpy()
    day_euro_cap = pd.Series(euro_idx_masked).groupby(day_key).transform("max").to_numpy()
    day_last_idx = pd.Series(idx_arr).groupby(day_key).transform("max").to_numpy()
    session_cap_idx = np.where(day_euro_cap >= 0, day_euro_cap, day_last_idx)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_level = 0.0
    stop_price = 0.0
    deadline_idx = -1

    for i in range(n):
        if in_position:
            hit_target = close[i] >= target_level
            hit_stop = close[i] <= stop_price
            hit_time = i >= deadline_idx
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
        else:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                target_level = window_open[i]
                stop_price = entry_price - k_stop * atr[i]
                deadline_idx = min(i + hold_bars, session_cap_idx[i])

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s