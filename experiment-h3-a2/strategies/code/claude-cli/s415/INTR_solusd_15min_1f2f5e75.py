import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "hora_ini": (0, 12, "int"),
    "ancho_franja": (1, 6, "int"),
    "percentil_tics": (5.0, 45.0, "float"),
    "vent_ref": (48, 500, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_ini, ancho_franja, percentil_tics, vent_ref, hold_bars):
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    ret = df["close"].pct_change()

    # Percentil causal del volumen (proxy de actividad de tics) dentro de la
    # ventana de referencia: usa solo datos hasta la barra actual.
    vol_pct_rank = df["volume"].rolling(vent_ref, min_periods=max(5, vent_ref // 4)).rank(pct=True) * 100.0

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vent_ref, min_periods=max(5, vent_ref // 4)).mean()

    out = pd.DataFrame(
        {
            "hour": hour,
            "ret": ret,
            "vol_pct_rank": vol_pct_rank,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ini, ancho_franja, percentil_tics, vent_ref, hold_bars):
    ind = indicators(df, hora_ini, ancho_franja, percentil_tics, vent_ref, hold_bars)

    hour = ind["hour"]
    ret = ind["ret"]
    vol_pct_rank = ind["vol_pct_rank"]
    atr = ind["atr"]

    # Franja horaria con posible envoltura sobre la medianoche UTC.
    in_window = ((hour - float(hora_ini)) % 24.0) < float(ancho_franja)
    thin_ticks = vol_pct_rank < float(percentil_tics)
    weak_bar = ret < 0.0

    signal = (in_window & thin_ticks & weak_bar).fillna(False).to_numpy(dtype=bool)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    stop_atr = 2.0  # multiplicador fijo de ATR para el stop (no es parámetro libre)

    in_position = False
    bars_held = 0
    signal_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(signal_high) and close[i] > signal_high:
                exit_now = True
            elif not np.isnan(stop_level) and close[i] < stop_level:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                signal_high = np.nan
                stop_level = np.nan
        else:
            # La señal se evalúa con el cierre de la barra anterior (i-1);
            # la entrada se ejecuta en la apertura de la barra actual (i).
            if i >= 1 and signal[i - 1] and not np.isnan(atr_vals[i - 1]):
                entries[i] = True
                in_position = True
                bars_held = 0
                signal_high = high[i - 1]
                stop_level = open_[i] - stop_atr * atr_vals[i - 1]

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits