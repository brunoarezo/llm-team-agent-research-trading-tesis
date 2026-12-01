import numpy as np
import pandas as pd

PARAM_SPACE = {
    "window_start": (16, 23, "int"),
    "window_len": (2, 8, "int"),
    "drop_mult": (0.3, 2.0, "float"),
    "activity_pctile": (10, 60, "int"),
    "hold_bars": (2, 10, "int"),
}


def _core(df, window_start, window_len, drop_mult, activity_pctile):
    """Cálculos causales compartidos por indicators() y generate_signals()."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    vol = df["volume"]

    # --- ATR(50) horario, usando solo información hasta la barra actual ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    # --- posición horaria dentro de la ventana (cíclica, mod 24) ---
    hour = df.index.hour
    pos = (hour - window_start) % 24
    in_window = pos < window_len
    pos_s = pd.Series(pos, index=df.index)
    hour_s = pd.Series(hour, index=df.index)

    # --- timestamp nocional de inicio de ventana de cada barra ---
    ws_dt = df.index - pd.to_timedelta(pos, unit="h")
    ws_key = pd.Series(ws_dt, index=df.index)

    # --- close al inicio de la ventana (lookup estrictamente pasado/presente) ---
    window_start_close = pd.Series(
        close.reindex(ws_dt).values, index=df.index
    )

    # --- retorno (en precio) acumulado desde el inicio de la ventana ---
    price_drop = close - window_start_close

    # --- volumen de tics medio de las barras transcurridas de la ventana ---
    avg_vol_in_window = pd.Series(np.nan, index=df.index)
    if in_window.any():
        sub_vol = vol.loc[in_window]
        sub_key = ws_key.loc[in_window]
        sub_avg = sub_vol.groupby(sub_key).transform(lambda s: s.expanding().mean())
        avg_vol_in_window.loc[in_window] = sub_avg.values

    # --- percentil histórico (mismas horas, hasta 60 ocurrencias previas) ---
    q = activity_pctile / 100.0
    activity_threshold = avg_vol_in_window.groupby(hour_s).transform(
        lambda s: s.shift(1).rolling(60, min_periods=20).quantile(q)
    )

    return {
        "atr50": atr50,
        "pos": pos_s,
        "in_window": in_window,
        "ws_key": ws_key,
        "window_start_close": window_start_close,
        "price_drop": price_drop,
        "avg_vol_in_window": avg_vol_in_window,
        "activity_threshold": activity_threshold,
    }


def indicators(df, window_start, window_len, drop_mult, activity_pctile, hold_bars):
    c = _core(df, window_start, window_len, drop_mult, activity_pctile)
    out = pd.DataFrame(index=df.index)
    out["atr50"] = c["atr50"]
    out["pos_in_window"] = c["pos"]
    out["in_window"] = c["in_window"].astype(float)
    out["window_start_close"] = c["window_start_close"]
    out["price_drop"] = c["price_drop"]
    out["avg_vol_in_window"] = c["avg_vol_in_window"]
    out["activity_threshold"] = c["activity_threshold"]
    out["drop_level"] = -drop_mult * c["atr50"]
    return out


def generate_signals(df, window_start, window_len, drop_mult, activity_pctile, hold_bars):
    c = _core(df, window_start, window_len, drop_mult, activity_pctile)

    in_window = c["in_window"]
    cond_drop = c["price_drop"] < (-drop_mult * c["atr50"])
    cond_activity = c["avg_vol_in_window"] < c["activity_threshold"]

    raw_signal = in_window & cond_drop.fillna(False) & cond_activity.fillna(False)

    # solo una entrada por ventana: nos quedamos con la primera señal verdadera
    cum_count = raw_signal.astype(int).groupby(c["ws_key"]).cumsum()
    entries_raw = raw_signal & (cum_count == 1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = df["close"].values
    entries_raw_arr = entries_raw.values
    ws_close_arr = c["window_start_close"].values
    ws_key_arr = c["ws_key"].values
    idx = df.index

    in_position = False
    entry_i = -1
    ws_close_pos = np.nan
    deadline_i = n

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            recovered = (not np.isnan(ws_close_pos)) and (close_arr[i] >= ws_close_pos)
            if bars_held >= hold_bars or recovered or i >= deadline_i:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_raw_arr[i] and not np.isnan(ws_close_arr[i]):
            in_position = True
            entry_i = i
            entries[i] = True
            ws_close_pos = ws_close_arr[i]
            deadline_ts = pd.Timestamp(ws_key_arr[i]) + pd.Timedelta(
                hours=window_len + 3
            )
            dpos = idx.searchsorted(deadline_ts)
            deadline_i = dpos if dpos < n else n - 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s