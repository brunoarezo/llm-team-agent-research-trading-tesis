import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (5, 11, "int"),
    "hora_cierre_ventana": (13, 20, "int"),
    "umbral_atr": (0.15, 1.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 25, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, hora_inicio, hora_cierre_ventana, umbral_atr, stop_atr, atr_period):
    atr = _atr(df, atr_period)
    hours = df.index.hour
    day = df.index.normalize()

    # ATR conocido justo antes de que abra la ventana europea, arrastrado
    # hacia adelante hasta que aparezca un nuevo valor pre-ventana (causal).
    is_pre_window = hours < hora_inicio
    atr_pre = atr.where(is_pre_window)
    atr_anchor = atr_pre.ffill()

    # Precio de apertura de la ventana: open de la primera barra de cada día
    # cuya hora coincide con hora_inicio, arrastrado dentro de ese mismo día.
    window_open_raw = df["open"].where(hours == hora_inicio)
    window_open = window_open_raw.groupby(day).ffill()

    in_window = (hours >= hora_inicio) & (hours < hora_cierre_ventana)

    cum_move = df["close"] - window_open
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_anchor"] = atr_anchor
    out["window_open"] = window_open
    out["cum_move"] = cum_move
    out["close_pos"] = close_pos
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, hora_inicio, hora_cierre_ventana, umbral_atr, stop_atr, atr_period):
    ind = indicators(df, hora_inicio, hora_cierre_ventana, umbral_atr, stop_atr, atr_period)

    in_window = ind["in_window"].astype(bool)
    cond = (
        in_window
        & ind["atr_anchor"].notna()
        & (ind["cum_move"] > umbral_atr * ind["atr_anchor"])
        & (ind["close_pos"] >= (2.0 / 3.0))
    )

    n = len(df)
    cond_np = cond.to_numpy()
    hours_np = df.index.hour.to_numpy()
    day_np = df.index.normalize().to_numpy()
    close_np = df["close"].to_numpy()
    high_np = df["high"].to_numpy()
    atr_np = ind["atr_anchor"].to_numpy()

    entries_np = np.zeros(n, dtype=bool)
    exits_np = np.zeros(n, dtype=bool)

    in_position = False
    entered_today = False
    entry_day = None
    running_max = -np.inf
    stop_level = -np.inf

    for i in range(n):
        cur_day = day_np[i]

        if not in_position:
            if entry_day is None or cur_day != entry_day:
                entered_today = False

            if (not entered_today) and cond_np[i]:
                entries_np[i] = True
                in_position = True
                entered_today = True
                entry_day = cur_day
                running_max = high_np[i]
                a = atr_np[i]
                stop_level = running_max - stop_atr * a if not math.isnan(a) else -np.inf
        else:
            if high_np[i] > running_max:
                running_max = high_np[i]
            a = atr_np[i]
            if not math.isnan(a):
                stop_level = running_max - stop_atr * a

            hit_stop = close_np[i] <= stop_level
            hit_close_time = hours_np[i] >= hora_cierre_ventana
            new_day = cur_day != entry_day

            if hit_stop or hit_close_time or new_day:
                exits_np[i] = True
                in_position = False
                running_max = -np.inf
                stop_level = -np.inf

    entries = pd.Series(entries_np, index=df.index)
    exits = pd.Series(exits_np, index=df.index)
    return entries, exits