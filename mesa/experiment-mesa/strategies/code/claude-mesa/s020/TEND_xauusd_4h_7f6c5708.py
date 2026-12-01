import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "thr_pct": (0.15, 1.5, "float"),
    "hold_days": (1, 6, "int"),
    "trail_n": (2, 8, "int"),
}


def indicators(df, thr_pct, hold_days, trail_n):
    close = df["close"]
    low = df["low"]
    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    # Close de la ultima barra de hora de broker 20 ya cerrada antes de t (no lookahead):
    # se marca el close solo en las barras de hora 20, se "arrastra" con ffill y se
    # desplaza una barra para que en t solo quede disponible lo que ya cerro antes de t.
    anchor_close_raw = close.where(hour == 20)
    ref = anchor_close_raw.ffill().shift(1)

    # Fecha (jornada de broker) a la que pertenece ese anclaje, con la misma mecanica.
    anchor_day_raw = day.where(hour == 20)
    ref_day = anchor_day_raw.ffill().shift(1)

    prev_day = day - pd.Timedelta(days=1)
    anchor_is_prev_day = (ref_day == prev_day)

    pct_vs_ref = close / ref - 1.0

    # Minimo de los low de las trail_n barras cerradas ANTERIORES a la barra actual.
    trail_min = low.shift(1).rolling(trail_n, min_periods=trail_n).min()

    out = pd.DataFrame(index=df.index)
    out["hora_broker"] = hour
    out["ref_ny20"] = ref
    out["anchor_is_prev_day"] = anchor_is_prev_day.astype(float)
    out["pct_vs_ref"] = pct_vs_ref
    out["trail_min"] = trail_min
    return out


def generate_signals(df, thr_pct, hold_days, trail_n):
    ind = indicators(df, thr_pct, hold_days, trail_n)

    hour = ind["hora_broker"].values
    ref = ind["ref_ny20"].values
    anchor_ok = ind["anchor_is_prev_day"].values
    pct_vs_ref = ind["pct_vs_ref"].values
    trail_min = ind["trail_min"].values
    close = df["close"].values

    n = len(df)
    thr = thr_pct / 100.0

    # Mascara de entrada: solo en la barra de hora 4 (bloque matinal de Shanghai),
    # con anclaje valido (pertenece a la jornada de broker inmediatamente anterior)
    # y prima minima sobre la liquidacion de NY.
    entry_mask = (
        (hour == 4)
        & (anchor_ok == 1.0)
        & ~np.isnan(ref)
        & ~np.isnan(pct_vs_ref)
        & (pct_vs_ref >= thr)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    pending_exit_next_bar = False
    hold_bars = hold_days * 6  # 6 barras de 4h por jornada de broker

    for i in range(n):
        if in_position:
            if pending_exit_next_bar:
                exits[i] = True
                in_position = False
                pending_exit_next_bar = False
                continue

            bars_held = i - entry_idx
            cond_a = bars_held >= hold_bars

            tm = trail_min[i]
            cond_b = (not math.isnan(tm)) and (close[i] < tm)

            rv = ref[i]
            cond_c = (not math.isnan(rv)) and (close[i] < rv)

            if cond_a or cond_b or cond_c:
                if hour[i] == 0:
                    # se posterga la salida al cierre de la siguiente barra (hora 4)
                    pending_exit_next_bar = True
                else:
                    exits[i] = True
                    in_position = False
        else:
            if entry_mask[i]:
                entries[i] = True
                in_position = True
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits