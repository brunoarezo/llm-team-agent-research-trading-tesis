import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (1.0, 6.0, "float"),
    "panic_win": (2, 15, "int"),
    "vol_mult": (1.0, 4.0, "float"),
    "confirm_win": (1, 8, "int"),
    "max_hold": (5, 30, "int"),
}


def indicators(df, drop_pct, panic_win, vol_mult, confirm_win, max_hold):
    close = df["close"]
    volume = df["volume"]

    vol_ma100 = volume.rolling(100, min_periods=100).mean()
    ref_close = close.shift(panic_win)
    # caída porcentual desde panic_win barras antes (negativa en caídas)
    drop_pct_val = (close - ref_close) / ref_close * 100.0
    vol_ratio = volume / vol_ma100

    is_panic = (drop_pct_val <= -drop_pct) & (vol_ratio >= vol_mult)

    out = pd.DataFrame(
        {
            "drop_pct_val": drop_pct_val,
            "vol_ratio": vol_ratio,
            "vol_ma100": vol_ma100,
            "is_panic": is_panic.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_pct, panic_win, vol_mult, confirm_win, max_hold):
    close = df["close"].values
    open_ = df["open"].values
    low = df["low"].values
    volume = df["volume"].values
    n = len(df)

    ind = indicators(df, drop_pct, panic_win, vol_mult, confirm_win, max_hold)
    is_panic = ind["is_panic"].values.astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    target_pct = 3.0  # retroceso fijo objetivo desde el precio de entrada, no es parámetro libre

    in_position = False
    entry_price = 0.0
    entry_idx = -1
    confirm_low = -np.inf

    # búsqueda de confirmación pendiente tras una barra de pánico
    searching = False
    panic_volume = 0.0
    search_deadline = -1

    for i in range(n):
        if np.isnan(close[i]) or np.isnan(open_[i]) or np.isnan(volume[i]):
            continue

        # --- gestión de posición abierta ---
        if in_position:
            bars_held = i - entry_idx
            hit_target = close[i] >= entry_price * (1.0 + target_pct / 100.0)
            timed_out = bars_held >= max_hold
            broke_confirm_low = close[i] < confirm_low

            if hit_target or timed_out or broke_confirm_low:
                exits[i] = True
                in_position = False
                entry_price = 0.0
                entry_idx = -1
                confirm_low = -np.inf
            # mientras está en posición no se buscan nuevas señales
            continue

        # --- búsqueda de confirmación activa tras un pánico previo ---
        if searching:
            confirmed = (close[i] > open_[i]) and (volume[i] < panic_volume)
            if confirmed:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
                confirm_low = low[i]
                searching = False
                panic_volume = 0.0
                search_deadline = -1
                continue
            elif i >= search_deadline:
                # se acabó la ventana sin confirmación: se cancela la señal
                searching = False
                panic_volume = 0.0
                search_deadline = -1
            # si no se confirmó pero sigue dentro de la ventana, seguir esperando

        # --- detección de nueva barra de pánico (solo si no hay búsqueda activa) ---
        if not searching and is_panic[i]:
            searching = True
            panic_volume = volume[i]
            search_deadline = i + confirm_win

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits