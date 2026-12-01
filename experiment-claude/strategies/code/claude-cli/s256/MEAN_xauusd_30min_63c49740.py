import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fix": (6, 22, "int"),
    "vent_h": (0.5, 4.0, "float"),
    "k_atr": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_fix, vent_h, k_atr, atr_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    atr_n_i = int(atr_n)

    # --- ATR causal (solo pasado + barra actual) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n_i, min_periods=atr_n_i).mean()

    # --- VWAP intradía acumulado, causal, reinicia cada día ---
    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * volume
    day_key = pd.Series(df.index.normalize(), index=df.index)
    cum_tp_vol = tp_vol.groupby(day_key).cumsum()
    cum_vol = volume.groupby(day_key).cumsum()
    vwap = cum_tp_vol / cum_vol.replace(0.0, np.nan)

    # --- dislocación en unidades de ATR (positivo = por debajo del VWAP) ---
    dislocation_atr = (vwap - close) / atr.replace(0.0, np.nan)

    # --- mínimo de las 5 barras PREVIAS (para detectar "nuevo mínimo de 6 barras") ---
    low_min_prev5 = low.shift(1).rolling(window=5, min_periods=5).min()

    # --- ventana horaria de ejecución del fixing (permite cruce de medianoche) ---
    hour_frac = pd.Series(
        df.index.hour + df.index.minute / 60.0, index=df.index
    )
    in_window = ((hour_frac - float(hora_fix)) % 24.0) < float(vent_h)

    out = pd.DataFrame(
        {
            "atr": atr,
            "vwap": vwap,
            "dislocation_atr": dislocation_atr,
            "low_min_prev5": low_min_prev5,
            "in_window": in_window.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_fix, vent_h, k_atr, atr_n, stop_atr):
    ind = indicators(df, hora_fix, vent_h, k_atr, atr_n, stop_atr)

    atr = ind["atr"]
    vwap = ind["vwap"]
    dislocation_atr = ind["dislocation_atr"]
    low_min_prev5 = ind["low_min_prev5"]
    in_window = ind["in_window"] > 0.5

    close = df["close"]
    low = df["low"]
    open_ = df["open"]

    dislocation_cond = dislocation_atr > float(k_atr)
    low_cond = low > low_min_prev5

    raw_signal = (
        in_window
        & dislocation_cond
        & low_cond
        & atr.notna()
        & vwap.notna()
        & low_min_prev5.notna()
    )
    raw_signal = raw_signal.fillna(False).to_numpy()

    day_arr = df.index.normalize().to_numpy()
    close_arr = close.to_numpy(dtype=float)
    open_arr = open_.to_numpy(dtype=float)
    vwap_arr = vwap.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_entry = False
    entry_price = np.nan
    entry_atr = np.nan

    for t in range(n):
        if pending_entry:
            in_position = True
            entry_price = open_arr[t]
            pending_entry = False

        if in_position:
            c = close_arr[t]
            is_last_of_day = (t == n - 1) or (day_arr[t] != day_arr[t + 1])
            hit_vwap = (not np.isnan(vwap_arr[t])) and (c >= vwap_arr[t])
            hit_stop = (not np.isnan(entry_atr)) and (
                c <= entry_price - float(stop_atr) * entry_atr
            )
            if hit_vwap or hit_stop or is_last_of_day:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if (not pending_entry) and raw_signal[t] and t < n - 1:
                entries[t] = True
                pending_entry = True
                entry_atr = atr_arr[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s