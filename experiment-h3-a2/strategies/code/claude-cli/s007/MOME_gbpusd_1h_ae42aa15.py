import pandas as pd
import numpy as np

# --- Supuestos de sesion (no son parametros libres: son definiciones de
# calendario de mercado, no variables de ajuste de la señal) ---
# Barras horarias en UTC. Londres abre ~08:00 UTC y la sesion europea
# (Londres) cierra ~16:00 UTC, justo antes de que domine la tarde de Nueva York.
LONDON_OPEN_HOUR = 8
EUROPEAN_CLOSE_HOUR = 16

PARAM_SPACE = {
    "open_bars": (2, 6, "int"),        # nº de barras de 1h que forman la ventana de apertura de Londres
    "min_move": (0.1, 1.5, "float"),   # múltiplo del ATR que debe superar el retorno de la ventana
    "atr_len": (5, 30, "int"),         # nº de barras para el ATR de referencia (previo a la ventana)
    "lookback_days": (10, 60, "int"),  # nº de sesiones cerradas previas para la mediana de volumen
}


def indicators(df, open_bars, min_move, atr_len, lookback_days):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    hours = df.index.hour
    dates = df.index.normalize()
    window_end_hour = LONDON_OPEN_HOUR + open_bars - 1
    is_window = pd.Series(
        (hours >= LONDON_OPEN_HOUR) & (hours <= window_end_hour), index=df.index
    )

    window_return = pd.Series(np.nan, index=df.index)
    window_high = pd.Series(np.nan, index=df.index)
    window_low = pd.Series(np.nan, index=df.index)
    window_vol = pd.Series(np.nan, index=df.index)
    atr_ref = pd.Series(np.nan, index=df.index)
    vol_median_prev = pd.Series(np.nan, index=df.index)
    window_close_flag = pd.Series(0.0, index=df.index)

    unique_days = np.sort(pd.unique(dates))
    closed_session_vols = []  # historial de volúmenes de ventanas ya cerradas, en orden cronológico

    for d in unique_days:
        day_mask = dates == d
        day_idx = df.index[day_mask]
        window_idx = df.index[day_mask & is_window.values]

        if len(window_idx) < open_bars:
            # ventana incompleta ese día (huecos de datos): no se opera ni se cuenta
            continue

        w_open = open_.loc[window_idx[0]]
        w_close = close.loc[window_idx[-1]]
        w_high = high.loc[window_idx].max()
        w_low = low.loc[window_idx].min()
        w_vol = volume.loc[window_idx].sum()
        w_return = w_close - w_open
        last_bar = window_idx[-1]

        pos_first = df.index.get_loc(window_idx[0])
        if pos_first == 0:
            continue
        atr_val = atr.iloc[pos_first - 1]  # ATR medido SOLO con barras anteriores a la ventana

        prev_vols = closed_session_vols[-lookback_days:] if closed_session_vols else []
        vol_med = np.median(prev_vols) if len(prev_vols) > 0 else np.nan

        day_bars_after = day_idx[day_idx >= last_bar]
        window_return.loc[day_bars_after] = w_return
        window_high.loc[day_bars_after] = w_high
        window_low.loc[day_bars_after] = w_low
        window_vol.loc[day_bars_after] = w_vol
        atr_ref.loc[day_bars_after] = atr_val
        vol_median_prev.loc[day_bars_after] = vol_med
        window_close_flag.loc[last_bar] = 1.0

        closed_session_vols.append(w_vol)

    return pd.DataFrame(
        {
            "window_return": window_return,
            "window_high": window_high,
            "window_low": window_low,
            "window_vol": window_vol,
            "atr_ref": atr_ref,
            "vol_median_prev": vol_median_prev,
            "window_close_flag": window_close_flag,
        },
        index=df.index,
    )


def generate_signals(df, open_bars, min_move, atr_len, lookback_days):
    ind = indicators(df, open_bars, min_move, atr_len, lookback_days)

    is_close_bar = ind["window_close_flag"] > 0.5
    cond_positive = ind["window_return"] > 0
    cond_magnitude = ind["window_return"].abs() > (min_move * ind["atr_ref"])
    cond_volume = ind["window_vol"] > ind["vol_median_prev"]

    entries = (is_close_bar & cond_positive & cond_magnitude & cond_volume).fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)

    low_arr = df["low"].to_numpy()
    hours_arr = df.index.hour.to_numpy()
    dates_arr = df.index.normalize().to_numpy()
    window_low_arr = ind["window_low"].to_numpy()

    n = len(df)
    entry_positions = np.where(entries.to_numpy())[0]

    for pos in entry_positions:
        d = dates_arr[pos]
        ref_low = window_low_arr[pos]

        exit_pos = None
        i = pos + 1
        while i < n and dates_arr[i] == d:
            if low_arr[i] <= ref_low:
                exit_pos = i
                break
            if hours_arr[i] >= EUROPEAN_CLOSE_HOUR:
                exit_pos = i
                break
            i += 1

        if exit_pos is None:
            # no se alcanzó la hora de cierre europeo dentro del mismo día (huecos de datos):
            # forzar salida en la última barra disponible de ese mismo día para no dejar overnight
            same_day_positions = np.where(dates_arr == d)[0]
            last_same_day = same_day_positions[-1]
            exit_pos = last_same_day if last_same_day > pos else pos

        exits.iloc[exit_pos] = True

    return entries, exits