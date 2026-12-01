import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 16, "int"),
    "dias_mask": (0, 31, "int"),
    "hold_bars": (1, 10, "int"),
    "stop_k": (0.5, 5.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _mask_to_days(dias_mask):
    """Bitmask de 5 bits -> lista de dias activos (0=lunes ... 4=viernes)."""
    m = int(dias_mask) % 32
    days = [d for d in range(5) if (m >> d) & 1]
    if not days:
        # Si el mask no activa ningun dia, se opera solo lunes como fallback
        # estable (sigue permitiendo que el parametro mueva la senal en el
        # resto de valores de mask).
        days = [0]
    return days


def indicators(df, hora_entrada, dias_mask, hold_bars, stop_k, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = pd.Series(df.index.hour, index=df.index, dtype="int64")
    dow = pd.Series(df.index.dayofweek, index=df.index, dtype="int64")

    dias_activos = _mask_to_days(dias_mask)
    dia_activo_flag = dow.isin(dias_activos).astype("int64")
    hora_objetivo_flag = (hour == int(hora_entrada)).astype("int64")

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["hour"] = hour
    out["dayofweek"] = dow
    out["dia_activo"] = dia_activo_flag
    out["hora_objetivo"] = hora_objetivo_flag
    return out


def generate_signals(df, hora_entrada, dias_mask, hold_bars, stop_k, atr_n):
    ind = indicators(df, hora_entrada, dias_mask, hold_bars, stop_k, atr_n)

    n = len(df)
    # Copias explicitas y "frescas" en arrays de numpy propios: se evita
    # depender de .values de Series derivadas de comparaciones/operaciones,
    # que en algunas versiones de pandas/numpy pueden devolver arrays
    # marcados como read-only.
    close = np.array(df["close"].to_numpy(), dtype="float64", copy=True)
    atr_arr = np.array(ind["atr"].to_numpy(), dtype="float64", copy=True)
    hora_objetivo = np.array(ind["hora_objetivo"].to_numpy(), dtype="int64", copy=True)
    dia_activo = np.array(ind["dia_activo"].to_numpy(), dtype="int64", copy=True)

    entry_cond = (hora_objetivo == 1) & (dia_activo == 1)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_idx = -1
    hb = int(hold_bars)
    k = float(stop_k)

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
            continue

        bars_held = i - entry_idx
        atr_val = atr_arr[i]

        stop_hit = False
        if entry_price != 0.0 and not np.isnan(atr_val):
            ret = (close[i] - entry_price) / entry_price
            threshold = (k * atr_val) / entry_price
            if ret <= -threshold:
                stop_hit = True

        if bars_held >= hb or stop_hit:
            exits_arr[i] = True
            in_position = False
            entry_price = 0.0
            entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits