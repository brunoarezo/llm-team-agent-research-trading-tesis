import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_toques": (6, 24, "int"),
    "toques_min": (2, 5, "int"),
    "max_barras": (4, 16, "int"),
}


def _compute_arrays(df, ventana_toques, toques_min, max_barras):
    """Calcula nivel, ATR(14) y toques, excluyendo las barras de las 00:00,
    y los re-expande al indice completo de df (NaN en barras no operables)."""
    n = len(df)
    hour = df.index.hour
    operable = hour != 0

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    op_idx = np.where(operable)[0]
    m = len(op_idx)

    op_high = high[op_idx]
    op_low = low[op_idx]
    op_close = close[op_idx]

    # ATR(14) causal, calculado solo sobre la secuencia de barras operables
    prev_close = np.empty(m)
    prev_close[:] = np.nan
    if m > 1:
        prev_close[1:] = op_close[:-1]
    range1 = op_high - op_low
    range2 = np.abs(op_high - prev_close)
    range3 = np.abs(op_low - prev_close)
    tr = np.nanmax(np.vstack([range1, range2, range3]), axis=0)
    if m > 0:
        tr[0] = range1[0]
    atr_op = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy()

    # nivel = maximo de los high de las ventana_toques barras OPERABLES anteriores
    op_high_series = pd.Series(op_high)
    nivel_op = (
        op_high_series.shift(1)
        .rolling(ventana_toques, min_periods=ventana_toques)
        .max()
        .to_numpy()
    )

    # toques: barras no contiguas en la ventana cuyo high cae en
    # [nivel - 0.25*ATR, nivel]; separadas por al menos 2 barras para contar distinto.
    toques_op = np.full(m, np.nan)
    for k in range(ventana_toques, m):
        lvl = nivel_op[k]
        a = atr_op[k]
        if np.isnan(lvl) or np.isnan(a):
            continue
        window_high = op_high[k - ventana_toques:k]
        lo_band = lvl - 0.25 * a
        mask = (window_high >= lo_band) & (window_high <= lvl)
        positions = np.where(mask)[0]
        count = 0
        last_pos = -10
        for p in positions:
            if p - last_pos >= 2:
                count += 1
                last_pos = p
        toques_op[k] = count

    nivel_full = np.full(n, np.nan)
    atr_full = np.full(n, np.nan)
    toques_full = np.full(n, np.nan)
    if m > 0:
        nivel_full[op_idx] = nivel_op
        atr_full[op_idx] = atr_op
        toques_full[op_idx] = toques_op

    return operable, nivel_full, atr_full, toques_full


def indicators(df, ventana_toques, toques_min, max_barras):
    operable, nivel_full, atr_full, toques_full = _compute_arrays(
        df, ventana_toques, toques_min, max_barras
    )
    out = pd.DataFrame(index=df.index)
    out["operable"] = operable.astype(float)
    out["nivel"] = nivel_full
    out["atr14"] = atr_full
    out["toques"] = toques_full
    out["umbral_entrada"] = nivel_full + 0.20 * atr_full
    return out


def generate_signals(df, ventana_toques, toques_min, max_barras):
    n = len(df)
    operable, nivel_full, atr_full, toques_full = _compute_arrays(
        df, ventana_toques, toques_min, max_barras
    )

    close = df["close"].to_numpy(dtype=float)
    hour = df.index.hour
    hour00 = hour == 0

    umbral = nivel_full + 0.20 * atr_full
    raw_entry = (
        operable
        & ~np.isnan(nivel_full)
        & ~np.isnan(atr_full)
        & ~np.isnan(toques_full)
        & (close > umbral)
        & (toques_full >= toques_min)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    pending_entry_exec_idx = None
    entry_level = None
    held_operable = 0

    for i in range(n - 1):
        if not in_pos:
            if raw_entry[i]:
                exec_idx = i + 1
                if exec_idx < n and hour00[exec_idx]:
                    exec_idx = i + 2
                if exec_idx is not None and exec_idx < n:
                    signal_idx = exec_idx - 1
                    entries[signal_idx] = True
                    in_pos = True
                    entry_level = nivel_full[i]
                    pending_entry_exec_idx = exec_idx
                    held_operable = 0
        else:
            if pending_entry_exec_idx is not None:
                if i < pending_entry_exec_idx:
                    continue
                pending_entry_exec_idx = None
                held_operable = 0

            if operable[i]:
                held_operable += 1
                cond_fail = (entry_level is not None) and (close[i] < entry_level)
                cond_time = held_operable >= max_barras
                if cond_fail or cond_time:
                    exec_idx = i + 1
                    if exec_idx < n and hour00[exec_idx]:
                        exec_idx = i + 2
                    if exec_idx is not None and exec_idx < n:
                        signal_idx = exec_idx - 1
                        exits[signal_idx] = True
                        in_pos = False
                        entry_level = None
                        held_operable = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s