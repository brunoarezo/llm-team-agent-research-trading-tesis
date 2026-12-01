import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (20, 200, "int"),       # ventana para media de volumen y ATR (centro ~100)
    "v": (1.5, 6.0, "float"),    # múltiplo de volumen sobre su media (centro ~3.0)
    "r": (0.3, 3.0, "float"),    # múltiplo de ATR exigido a la caída de la barra (centro ~1.2)
    "k_exit": (0.2, 1.5, "float"),   # objetivo de beneficio en múltiplos de ATR (centro ~0.6)
    "max_bars": (4, 30, "int"),  # barras máximas en posición (centro ~12 = 3h en 15min)
}

_LOW_LOOKBACK = 10        # barras previas para el mínimo reciente
_STOP_ATR_MULT = 1.5      # múltiplo de ATR para el stop
_SESSION_START_MIN = 9 * 60 + 30   # 09:30 ET
_SESSION_END_MIN = 16 * 60         # 16:00 ET
_BAR_MINUTES = 15


def _minute_of_day(index):
    if getattr(index, "tz", None) is not None:
        local = index.tz_convert("America/New_York")
    else:
        local = index
    return local.hour * 60 + local.minute


def _session_masks(df):
    minutes = _minute_of_day(df.index)
    in_session = (minutes >= _SESSION_START_MIN) & (minutes < _SESSION_END_MIN)
    is_last_bar = in_session & (minutes >= _SESSION_END_MIN - _BAR_MINUTES)
    return (
        pd.Series(in_session, index=df.index),
        pd.Series(is_last_bar, index=df.index),
    )


def indicators(df, n, v, r, k_exit, max_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    vol_ma = volume.rolling(n, min_periods=n).mean()
    volume_ratio = volume / vol_ma

    bar_return = close / open_ - 1.0
    return_threshold = -r * atr / close

    # mínimo de las 10 barras ANTERIORES (excluye la barra actual: evita la
    # contradicción de comparar el close contra un mínimo que lo incluye a él mismo)
    low_prev_min = low.shift(1).rolling(_LOW_LOOKBACK, min_periods=_LOW_LOOKBACK).min()

    in_session, is_last_bar = _session_masks(df)

    out = pd.DataFrame(
        {
            "atr": atr,
            "vol_ma": vol_ma,
            "volume_ratio": volume_ratio,
            "bar_return": bar_return,
            "return_threshold": return_threshold,
            "low_prev_min": low_prev_min,
            "in_session": in_session.astype(float),
            "is_last_session_bar": is_last_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, v, r, k_exit, max_bars):
    ind = indicators(df, n, v, r, k_exit, max_bars)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    vol_ma = ind["vol_ma"].to_numpy()
    volume = df["volume"].to_numpy()
    bar_return = ind["bar_return"].to_numpy()
    low_prev_min = ind["low_prev_min"].to_numpy()
    in_session = ind["in_session"].to_numpy() > 0.5
    is_last_bar = ind["is_last_session_bar"].to_numpy() > 0.5

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    valid = (
        ~np.isnan(atr)
        & ~np.isnan(vol_ma)
        & ~np.isnan(low_prev_min)
        & (vol_ma > 0)
    )

    cond_a = valid & (volume > v * vol_ma)
    cond_b = valid & (bar_return < -r * atr / np.where(close != 0, close, np.nan))
    cond_c = valid & (close < low_prev_min)
    candidate_entry = cond_a & cond_b & cond_c & in_session

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_i = -1

    for i in range(n_bars):
        if not in_position:
            if candidate_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                entry_i = i
        else:
            bars_held = i - entry_i
            target = entry_price + k_exit * entry_atr
            stop = entry_price - _STOP_ATR_MULT * entry_atr
            hit_target = close[i] > target
            hit_stop = close[i] < stop
            time_out = bars_held >= max_bars
            session_close = is_last_bar[i] or (not in_session[i])

            if hit_target or hit_stop or time_out or session_close:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_i = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits