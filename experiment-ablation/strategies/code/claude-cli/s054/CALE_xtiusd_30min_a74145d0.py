import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window_hour": (10, 17, "int"),
    "k_sigma": (0.3, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, window_hour, k_sigma, hold_bars, stop_atr, vol_lookback):
    idx = df.index
    hours = idx.hour

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    session = _session_id(idx)

    # Ventana de settlement: 2 barras de 30min a partir de window_hour (UTC)
    in_window = (hours == window_hour) | (
        (hours == window_hour) & (idx.minute >= 0)
    )
    # más explícito: barra de inicio y la siguiente (30 min después)
    start_mask = (hours == window_hour) & (idx.minute == 0)
    # construimos in_window como start OR (start desplazado una barra hacia adelante)
    start_flags = pd.Series(start_mask.astype(int), index=idx)
    next_flags = start_flags.shift(1).fillna(0).astype(bool)
    in_window = start_mask | next_flags

    # precio de apertura de la ventana (primer close/open de la barra "start")
    window_open = df["open"].where(start_mask)
    window_open = window_open.groupby(session).ffill()

    # retorno acumulado dentro de la ventana, evaluado en la última barra de la ventana
    window_close = df["close"].where(in_window)
    window_ret = (window_close - window_open) / window_open

    # volumen agregado de la ventana por sesión
    window_vol = df["volume"].where(in_window, 0.0)
    window_vol_cum = window_vol.groupby(session).cumsum()

    # marca de fin de ventana: la barra "next" (segunda barra de la ventana)
    window_end = next_flags

    # serie de volumen total de ventana, solo definida en window_end, propagada
    settlement_vol = window_vol_cum.where(window_end)
    settlement_vol = settlement_vol.groupby(session).ffill()

    # retorno de ventana solo definido en window_end, propagado
    settlement_ret = window_ret.where(window_end)
    settlement_ret = settlement_ret.groupby(session).ffill()

    settlement_open = window_open  # ya propagado por sesión

    # mediana histórica del volumen de settlement en las últimas vol_lookback sesiones
    # (solo usando valores ya observados en sesiones anteriores, sin mirar la sesión actual)
    daily_settlement_vol = settlement_vol.groupby(session).last()
    daily_vol_median_hist = daily_settlement_vol.shift(1).rolling(
        vol_lookback, min_periods=5
    ).median()
    vol_median_by_session = session.map(daily_vol_median_hist)
    vol_median_by_session.index = idx

    threshold = -k_sigma * (atr20 / df["close"])

    out = pd.DataFrame(index=idx)
    out["atr20"] = atr20
    out["window_open"] = settlement_open
    out["settlement_ret"] = settlement_ret
    out["settlement_vol"] = settlement_vol
    out["vol_median_hist"] = vol_median_by_session
    out["threshold"] = threshold
    out["window_end"] = window_end
    return out


def generate_signals(df, window_hour, k_sigma, hold_bars, stop_atr, vol_lookback):
    ind = indicators(df, window_hour, k_sigma, hold_bars, stop_atr, vol_lookback)
    idx = df.index
    session = _session_id(idx)

    settlement_ret = ind["settlement_ret"]
    threshold = ind["threshold"]
    settlement_vol = ind["settlement_vol"]
    vol_median_hist = ind["vol_median_hist"]
    window_end = ind["window_end"]
    window_open = ind["window_open"]
    atr20 = ind["atr20"]

    cond_ret = settlement_ret < threshold
    cond_vol = settlement_vol > vol_median_hist
    setup = cond_ret & cond_vol & window_end.fillna(False)
    setup = setup.fillna(False)

    # entrada en la barra siguiente al cierre de la ventana
    entries = setup.shift(1).fillna(False)

    entries = entries & df["close"].notna() & atr20.notna() & vol_median_hist.notna()

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_price = np.full(n, np.nan)
    entry_bar = np.full(n, -1, dtype=int)
    entry_atr = np.full(n, np.nan)
    entry_wopen = np.full(n, np.nan)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = atr20.values
    wopen_vals = window_open.values
    session_vals = session.values
    entries_vals = entries.values

    in_position = False
    cur_entry_idx = -1
    cur_entry_price = np.nan
    cur_entry_atr = np.nan
    cur_entry_wopen = np.nan
    cur_entry_session = None

    for i in range(n):
        if in_position:
            bars_held = i - cur_entry_idx
            stop_level = cur_entry_price - stop_atr * cur_entry_atr
            session_changed = session_vals[i] != cur_entry_session

            exit_now = False
            if bars_held >= hold_bars:
                exit_now = True
            if not np.isnan(cur_entry_wopen) and close[i] >= cur_entry_wopen:
                exit_now = True
            if low[i] <= stop_level:
                exit_now = True
            if session_changed:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_vals[i]:
            in_position = True
            cur_entry_idx = i
            cur_entry_price = close[i]
            cur_entry_atr = atr_vals[i]
            cur_entry_wopen = wopen_vals[i]
            cur_entry_session = session_vals[i]

    entries = entries & (~exits)

    return entries, exits