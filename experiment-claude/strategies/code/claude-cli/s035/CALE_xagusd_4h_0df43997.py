import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "k_filtro": (-5.0, 5.0, "float"),
    "hold_bars": (2, 30, "int"),
    "k_stop": (0.5, 5.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _week_key(df):
    iso = df.index.isocalendar()
    return pd.Series(iso["year"].astype(int) * 100 + iso["week"].astype(int), index=df.index)


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def _entry_candidate(df, hora_entrada, week_key):
    hour = pd.Series(df.index.hour, index=df.index)
    mask = hour > hora_entrada
    # primera barra True dentro de cada semana (no mira hacia adelante: cumsum
    # solo acumula lo ya visto hasta la barra actual dentro del grupo)
    grp_cum = mask.groupby(week_key).cumsum()
    return mask & (grp_cum == 1)


def _prev_week_return(df, week_key):
    weekly = df.groupby(week_key).agg(w_open=("open", "first"), w_close=("close", "last"))
    weekly = weekly.sort_index()
    weekly["w_return"] = weekly["w_close"] / weekly["w_open"] - 1.0
    # la semana anterior ya está completamente cerrada cuando arranca la
    # semana actual: no hay look-ahead al usar shift a nivel semanal
    weekly["prev_w_return"] = weekly["w_return"].shift(1)
    return week_key.map(weekly["prev_w_return"])


def indicators(df, hora_entrada, k_filtro, hold_bars, k_stop, n_atr):
    week_key = _week_key(df)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    prev_week_return = _prev_week_return(df, week_key)
    atr = _atr(df, n_atr)
    entry_candidate = _entry_candidate(df, hora_entrada, week_key).astype(float)
    filtro_ok = (prev_week_return < (k_filtro / 100.0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["week_key"] = week_key.astype(float)
    out["prev_week_return_pct"] = prev_week_return * 100.0
    out["atr"] = atr
    out["entry_candidate"] = entry_candidate
    out["filtro_participacion_ok"] = filtro_ok
    return out


def generate_signals(df, hora_entrada, k_filtro, hold_bars, k_stop, n_atr):
    week_key = _week_key(df)
    entry_candidate = _entry_candidate(df, hora_entrada, week_key)
    prev_week_return = _prev_week_return(df, week_key)
    filtro_ok = prev_week_return < (k_filtro / 100.0)
    atr = _atr(df, n_atr)

    entry_signal = (entry_candidate & filtro_ok).to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_price = np.nan
    atr_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
                entry_price = close[i]
                atr_at_entry = atr_vals[i]
        else:
            bars_held = i - entry_bar
            stop_price = entry_price - k_stop * atr_at_entry
            hit_stop = (not np.isnan(stop_price)) and (low[i] <= stop_price)
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_price = np.nan
                atr_at_entry = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits