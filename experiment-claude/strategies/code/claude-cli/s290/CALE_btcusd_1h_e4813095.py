import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 18, "int"),
    "umbral_desc": (0.1, 1.5, "float"),
    "hold_bars": (8, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, umbral_desc, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dow = df.index.dayofweek
    hour = df.index.hour

    is_friday = dow == 4
    is_at_ref_hour = hour == 21
    friday_ref_mask = is_friday & is_at_ref_hour

    # Referencia del viernes 21 UTC, propagada hacia adelante (ffill),
    # nunca hacia atrás: en cada barra solo conocemos el último valor pasado.
    friday_close_raw = close.where(friday_ref_mask)
    friday_ref_close = friday_close_raw.ffill()

    # Descuento actual respecto al cierre de referencia del viernes.
    discount_pct = (friday_ref_close - close) / friday_ref_close * 100.0

    # ATR(24) causal.
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["dayofweek"] = dow
    out["hour"] = hour
    out["friday_ref_close"] = friday_ref_close
    out["discount_pct"] = discount_pct
    out["atr24"] = atr24
    return out


def generate_signals(df, hora_entrada, umbral_desc, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, umbral_desc, hold_bars, stop_atr)

    close = df["close"]
    dow = ind["dayofweek"]
    hour = ind["hour"]
    friday_ref_close = ind["friday_ref_close"]
    discount_pct = ind["discount_pct"]
    atr24 = ind["atr24"]

    is_sunday = dow == 6
    has_ref = friday_ref_close.notna() & atr24.notna()
    condicion_base = is_sunday & (hour >= hora_entrada) & has_ref & (discount_pct >= umbral_desc)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ref_vals = friday_ref_close.values
    atr_vals = atr24.values
    cond_vals = condicion_base.values
    dow_vals = dow.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    entered_this_sunday = False
    last_sunday_block = -1

    # Identificamos cada "bloque de domingo" por un contador de cambios de
    # semana usando la posición del primer domingo consecutivo.
    sunday_block_id = -1
    prev_is_sunday = False

    for i in range(n):
        is_sun = dow_vals[i] == 6
        if is_sun and not prev_is_sunday:
            sunday_block_id += 1
            entered_this_sunday = False
        prev_is_sunday = is_sun

        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= ref_vals[entry_idx] if not np.isnan(ref_vals[entry_idx]) else False
            hit_stop = close_vals[i] <= stop_price
            time_exit = bars_held >= hold_bars
            if recovered or hit_stop or time_exit:
                exits[i] = True
                in_position = False
            continue

        if is_sun and cond_vals[i] and not entered_this_sunday:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            atr_here = atr_vals[i]
            stop_price = entry_price - stop_atr * atr_here if not np.isnan(atr_here) else -np.inf
            entered_this_sunday = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits