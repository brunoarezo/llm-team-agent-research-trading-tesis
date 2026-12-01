import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "expansion_mult": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "trend_n": (20, 200, "int"),
    "hold_bars": (2, 40, "int"),
}

# Constantes fijas (no son parametros libres del espacio de busqueda,
# pero forman parte de la logica de la estrategia).
_CLOSE_PCT_THRESHOLD = 0.35   # cierre en el 35% inferior del rango de la barra
_VOL_N = 20                   # ventana de la media de volumen de referencia
_STOP_MULT = 1.0              # multiplicador de ATR para el stop
_SESSION_START_HOUR = 10      # hora de cierre de barra minima (sesion de contado EE.UU.)
_SESSION_END_HOUR = 16        # hora de cierre de barra maxima (cierre de la sesion de contado)


def indicators(df, atr_n, expansion_mult, vol_mult, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR "previo" (excluye la barra actual) usado para comparar la barra
    # actual contra el rango normal reciente, y ATR "actual" (incluye la
    # barra en curso, ya cerrada) usado para fijar el stop al entrar.
    atr_prev = true_range.shift(1).rolling(atr_n, min_periods=atr_n).mean()
    atr_current = true_range.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    volume_avg_prev = volume.shift(1).rolling(_VOL_N, min_periods=_VOL_N).mean()

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_prev"] = atr_prev
    out["atr_current"] = atr_current
    out["close_position"] = close_position
    out["volume_avg_prev"] = volume_avg_prev
    out["trend_sma"] = trend_sma
    out["expansion_ratio"] = true_range / atr_prev
    out["volume_ratio"] = volume / volume_avg_prev
    return out


def generate_signals(df, atr_n, expansion_mult, vol_mult, trend_n, hold_bars):
    ind = indicators(df, atr_n, expansion_mult, vol_mult, trend_n, hold_bars)

    hour = pd.Series(df.index.hour, index=df.index)
    session_mask = (hour >= _SESSION_START_HOUR) & (hour <= _SESSION_END_HOUR)

    bearish_bar = df["close"] < df["open"]
    capitulation_close = ind["close_position"] <= _CLOSE_PCT_THRESHOLD
    expansion = ind["true_range"] > (expansion_mult * ind["atr_prev"])
    volume_spike = df["volume"] > (vol_mult * ind["volume_avg_prev"])
    uptrend = df["close"] > ind["trend_sma"]

    raw_entries = (
        bearish_bar
        & capitulation_close
        & expansion
        & volume_spike
        & uptrend
        & session_mask
    ).fillna(False).to_numpy()

    n = len(df)
    close_arr = df["close"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    atr_arr = ind["atr_current"].to_numpy(dtype=float)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_target = close_arr[i] > entry_high
            hit_stop = (not np.isnan(entry_atr)) and (
                close_arr[i] < (entry_low - _STOP_MULT * entry_atr)
            )
            hit_time = bars_since_entry >= hold_bars
            if hit_target or hit_stop or hit_time:
                exits_out[i] = True
                in_position = False
        elif raw_entries[i]:
            entries_out[i] = True
            in_position = True
            entry_high = high_arr[i]
            entry_low = low_arr[i]
            entry_atr = atr_arr[i]
            bars_since_entry = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits