import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr_mult": (0.3, 2.0, "float"),
    "atr_len": (10, 80, "int"),
    "hold_bars": (2, 24, "int"),
    "release_window_bars": (1, 4, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, drop_atr_mult, atr_len, hold_bars, release_window_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    # ATR usado para comparar la barra del dato: valor hasta la barra anterior
    atr_prev = atr.shift(1)

    bar_return = df["close"] - df["close"].shift(1)

    hour = df.index.hour
    weekday = df.index.weekday  # 2 = miércoles

    is_wednesday = weekday == 2
    # ventana de publicacion: 14:30-15:00 UTC -> barra que contiene o sigue
    # inmediatamente, es decir la barra horaria 14:00 (14:00-15:00) o la 15:00
    # segun granularidad; usamos la barra con hour==14 como la "barra del dato".
    release_hour = 14
    is_release_bar = is_wednesday & (hour == release_hour)

    drop_threshold = drop_atr_mult * atr_prev
    drop_magnitude = (-bar_return).where(bar_return < 0, 0.0)
    exceeds_drop = drop_magnitude > drop_threshold

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_return"] = bar_return
    out["drop_magnitude"] = drop_magnitude
    out["drop_threshold"] = drop_threshold
    out["is_release_bar"] = is_release_bar
    out["exceeds_drop"] = exceeds_drop
    out["is_wednesday"] = is_wednesday
    out["weekday"] = weekday
    out["hour"] = hour
    return out


def generate_signals(df, drop_atr_mult, atr_len, hold_bars, release_window_bars):
    ind = indicators(df, drop_atr_mult, atr_len, hold_bars, release_window_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_wednesday = ind["is_wednesday"].to_numpy()
    hour = ind["hour"].to_numpy()
    weekday = ind["weekday"].to_numpy()
    exceeds_drop = ind["exceeds_drop"].to_numpy()
    close = df["close"].to_numpy()

    release_hour = 14

    in_position = False
    entry_idx = -1
    ref_level = np.nan
    entry_wed_marker = -1  # indice del dia-miercoles (posicion aproximada) para evitar reentradas

    # Identificar, para cada miercoles, el indice de la barra de referencia
    # (cierre previo a la publicacion) y evaluar la ventana de deteccion.
    last_wed_group_start = -1
    wed_already_triggered = False

    i = 0
    while i < n:
        if in_position:
            bars_held = i - entry_idx
            recovered = close[i] >= ref_level
            # fin forzoso jueves (weekday==3) al cierre de dia -> usamos ultima barra
            # del jueves disponible (hour mas alta de ese dia) como limite
            is_thursday = weekday[i] == 3
            # cierre forzoso: si es jueves y la siguiente barra ya no es jueves
            force_close_thursday = False
            if is_thursday:
                if i == n - 1 or weekday[i + 1] != 3:
                    force_close_thursday = True

            if recovered or bars_held >= hold_bars or force_close_thursday:
                exits.iloc[i] = True
                in_position = False
            i += 1
            continue

        # buscar nueva entrada: solo miercoles, dentro de la ventana de
        # release_window_bars barras a partir de la barra de publicacion
        if is_wednesday[i] and hour[i] == release_hour:
            # nuevo miercoles: resetear marcador de disparo
            if last_wed_group_start != i:
                last_wed_group_start = i
                wed_already_triggered = False

            window_end = min(i + release_window_bars, n)
            triggered = False
            for j in range(i, window_end):
                if weekday[j] != 2:
                    break
                if not wed_already_triggered and exceeds_drop[j]:
                    entries.iloc[j] = True
                    in_position = True
                    entry_idx = j
                    ref_level = close[j - 1] if j - 1 >= 0 else close[j]
                    wed_already_triggered = True
                    triggered = True
                    i = j
                    break
            if triggered:
                i += 1
                continue

        i += 1

    return entries, exits