import pandas as pd
import numpy as np

PARAM_SPACE = {
    "apertura_hora": (6, 10, "int"),
    "desplaz_atr": (0.5, 2.5, "float"),
    "ma_len": (50, 350, "int"),
    "rec_frac": (0.2, 0.9, "float"),
    "hold_bars": (2, 10, "int"),
}


def _signal_window_mask(df, apertura_hora):
    hours = df.index.hour
    return (hours >= apertura_hora) & (hours < apertura_hora + 2)


def indicators(df, apertura_hora, desplaz_atr, ma_len, rec_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    bar_return = close / open_ - 1.0
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    in_window = _signal_window_mask(df, apertura_hora)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["ma"] = ma
    out["bar_return"] = bar_return
    out["close_pos_in_range"] = close_pos_in_range
    out["in_opening_window"] = in_window.astype(int)
    out["day"] = df.index.normalize()
    return out


def generate_signals(df, apertura_hora, desplaz_atr, ma_len, rec_frac, hold_bars):
    ind = indicators(df, apertura_hora, desplaz_atr, ma_len, rec_frac, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    atr = ind["atr14"]
    ma = ind["ma"]
    bar_return = ind["bar_return"]
    close_pos = ind["close_pos_in_range"]
    in_window = ind["in_opening_window"].astype(bool)
    day = ind["day"]

    # Condiciones evaluadas sobre la barra que ACABA de cerrar (índice i),
    # la entrada se dispara en la apertura de la barra i+1.
    cond_window = in_window
    cond_down_move = (-bar_return) > (desplaz_atr * atr / open_.replace(0.0, np.nan))
    cond_lower_third = close_pos <= (1.0 / 3.0)
    cond_above_ma = close > ma

    signal_bar = cond_window & cond_down_move & cond_lower_third & cond_above_ma
    signal_bar = signal_bar.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entered_today = {}
    position_open = False
    entry_idx = None
    entry_price = None
    signal_low = None
    signal_high = None
    signal_atr = None
    entry_day = None

    day_vals = day.values
    sig_vals = signal_bar.values
    open_vals = open_.values
    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    atr_vals = atr.values

    for i in range(n - 1):
        this_day = day_vals[i]

        if position_open:
            # Comprobar condiciones de salida en la barra actual (i), que ya está abierta
            bar_h = high_vals[i]
            bar_l = low_vals[i]
            bar_c = close_vals[i]

            bars_held = i - entry_idx

            # (a) recuperación de rec_frac del rango de la barra de señal desde entry_price
            signal_range = signal_high - signal_low
            target_price = entry_price + rec_frac * signal_range
            hit_target = bar_h >= target_price

            # (c) invalidación: cierre por debajo del mínimo de señal menos colchón
            invalid_level = signal_low - 0.25 * signal_atr
            hit_invalid = bar_c < invalid_level

            # (b) hold_bars barras desde la entrada
            hit_hold = bars_held >= hold_bars

            # (d) fin de sesión europea: cambio de día o fin de ventana horaria "diaria"
            next_day = day_vals[i + 1] if i + 1 < n else None
            end_of_session = (next_day is not None) and (next_day != entry_day)

            if hit_target or hit_invalid or hit_hold or end_of_session:
                exits.iloc[i] = True
                position_open = False
                entry_idx = None

        else:
            if sig_vals[i] and not entered_today.get(this_day, False):
                # Entrada en la apertura de la barra siguiente (i+1)
                entries.iloc[i + 1] = True
                entered_today[this_day] = True
                position_open = True
                entry_idx = i + 1
                entry_price = open_vals[i + 1]
                signal_low = low_vals[i]
                signal_high = high_vals[i]
                signal_atr = atr_vals[i]
                entry_day = day_vals[i + 1]

    # Si queda una posición abierta al final de los datos, forzar cierre en la última barra
    if position_open and entry_idx is not None and entry_idx < n:
        exits.iloc[n - 1] = True

    return entries, exits