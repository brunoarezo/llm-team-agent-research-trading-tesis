import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_gap": (0.2, 1.2, "float"),
    "max_gap": (1.5, 5.0, "float"),
    "atr_period": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, k_gap, max_gap, atr_period, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Día natural de cada barra, para detectar la primera barra de la sesión.
    day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = day.ne(day.shift(1))
    is_first_bar.iloc[0] = True

    prev_close = close.shift(1)

    # True range y ATR clásicos, solo con información pasada/actual.
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    # Cierre del día anterior, fijado en la primera barra de cada día y
    # propagado hacia adelante (ffill: solo mira hacia atrás).
    prev_day_close_raw = prev_close.where(is_first_bar)
    prev_day_close = prev_day_close_raw.ffill()

    # Gap bajista de apertura normalizado por ATR (positivo = hueco a la baja).
    gap = prev_day_close - open_
    gap_norm = gap / atr

    mid_range = (high + low) / 2.0
    absorption = close > mid_range

    cond_gap_down = gap_norm > k_gap
    cond_gap_not_extreme = gap_norm <= max_gap
    cond_B = is_first_bar & cond_gap_down & cond_gap_not_extreme & absorption

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_day_close"] = prev_day_close
    out["gap_norm"] = gap_norm
    out["mid_range"] = mid_range
    out["is_first_bar"] = is_first_bar.astype(int)
    out["absorption"] = absorption.astype(int)
    out["cond_B"] = cond_B.astype(int)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, k_gap, max_gap, atr_period, hold_max):
    ind = indicators(df, k_gap, max_gap, atr_period, hold_max)
    cond_B = ind["cond_B"].astype(bool)
    prev_day_close = ind["prev_day_close"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    pending_entry = False
    target_pending = np.nan
    target = np.nan
    bars_in_trade = 0

    for i in range(n):
        # Ejecuta en esta barra la entrada detectada al cierre de la barra B anterior.
        if pending_entry and not in_position:
            entries.iat[i] = True
            in_position = True
            bars_in_trade = 0
            target = target_pending
            pending_entry = False

        if in_position:
            bars_in_trade += 1
            c = close.iat[i]
            if (not math.isnan(c) and not math.isnan(target) and c > target) or bars_in_trade >= hold_max:
                exits.iat[i] = True
                in_position = False

        # Detecta condiciones en la barra B actual (ya cerrada) para entrar en la siguiente.
        if not in_position and not pending_entry and bool(cond_B.iat[i]):
            pending_entry = True
            target_pending = prev_day_close.iat[i]

    return entries, exits