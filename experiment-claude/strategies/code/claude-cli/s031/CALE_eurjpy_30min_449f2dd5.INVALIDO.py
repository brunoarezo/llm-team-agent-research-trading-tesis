import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_z": (0.3, 3.0, "float"),       # umbral de desplazamiento normalizado para disparar la entrada
    "atr_period": (5, 30, "int"),         # dias para el ATR diario usado en la normalizacion
    "hold_bars": (4, 20, "int"),          # barras de 30min maximas en posicion
    "stop_atr": (0.3, 3.0, "float"),      # stop en multiplos de ATR por debajo del precio de entrada
    "recovery_frac": (0.3, 1.7, "float"), # fraccion del desplazamiento de Tokio que debe recuperarse para salir antes
}


def _session_masks(idx):
    hour = idx.hour
    minute = idx.minute
    tokyo_start_mask = (hour == 0) & (minute == 0)   # primera barra de la sesion de Tokio (00:00 UTC)
    tokyo_end_mask = (hour == 5) & (minute == 30)     # ultima barra de la sesion de Tokio (05:30-06:00 UTC)
    entry_bar_mask = (hour == 6) & (minute == 0)      # primera barra tras el cierre de Tokio
    return tokyo_start_mask, tokyo_end_mask, entry_bar_mask


def indicators(df, entry_z, atr_period, hold_bars, stop_atr, recovery_frac):
    idx = df.index
    tokyo_start_mask, tokyo_end_mask, entry_bar_mask = _session_masks(idx)

    # Precio de apertura y cierre de la sesion de Tokio, propagados solo hacia
    # adelante en el tiempo (ffill es causal: nunca usa informacion futura).
    raw_open = pd.Series(np.where(tokyo_start_mask, df["close"].values, np.nan), index=idx)
    raw_close = pd.Series(np.where(tokyo_end_mask, df["close"].values, np.nan), index=idx)
    tokyo_open = raw_open.ffill()
    tokyo_close = raw_close.ffill()

    # Desplazamiento de la sesion de Tokio mas reciente ya completada
    d = tokyo_close - tokyo_open

    # ATR diario calculado solo con dias completos anteriores (sin lookahead).
    daily_high = df["high"].resample("D").max()
    daily_low = df["low"].resample("D").min()
    daily_close = df["close"].resample("D").last()
    prev_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    # se usa el ATR conocido ANTES de que empiece el dia (shift positivo, causal)
    atr_usable = atr_daily.shift(1)

    day_key = idx.normalize()
    atr_mapped = atr_usable.reindex(day_key)
    atr = pd.Series(atr_mapped.values, index=idx).ffill()

    z = d / atr.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["tokyo_open"] = tokyo_open
    out["tokyo_close"] = tokyo_close
    out["d"] = d
    out["atr"] = atr
    out["z"] = z
    out["entry_bar"] = entry_bar_mask
    return out


def generate_signals(df, entry_z, atr_period, hold_bars, stop_atr, recovery_frac):
    ind = indicators(df, entry_z, atr_period, hold_bars, stop_atr, recovery_frac)
    n = len(df)

    entry_signal = (ind["entry_bar"] & ind["z"].notna() & (ind["z"] < -entry_z)).values

    close = df["close"].values
    tokyo_close_vals = ind["tokyo_close"].values
    d_vals = ind["d"].values
    atr_vals = ind["atr"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    recovery_target = np.nan
    stop_price = -np.inf

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                # nivel al que el desplazamiento de Tokio se considera deshecho
                recovery_target = tokyo_close_vals[i] - recovery_frac * d_vals[i]
                atr_i = atr_vals[i]
                stop_price = entry_price - stop_atr * atr_i if not np.isnan(atr_i) else -np.inf
        else:
            bars_held = i - entry_idx
            hit_recovery = (not np.isnan(recovery_target)) and (close[i] >= recovery_target)
            hit_stop = close[i] <= stop_price
            hit_time = bars_held >= hold_bars

            if hit_recovery or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                recovery_target = np.nan
                stop_price = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits