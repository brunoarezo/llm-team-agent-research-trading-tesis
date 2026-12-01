import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_toques": (10, 100, "int"),
    "toques_min": (2, 6, "int"),
    "max_barras": (1, 10, "int"),
}


def _bars_operables_mask(df):
    # La barra de las 00:00 cubre el corte de mantenimiento (NY 17:00-19:00)
    # y su rango no es rango negociado: queda excluida de todo.
    return df.index.hour != 0


def _compute_base(df, ventana_toques):
    operable = _bars_operables_mask(df)
    idx_op = df.index[operable]

    high_op = df.loc[operable, "high"].to_numpy(dtype=float)
    low_op = df.loc[operable, "low"].to_numpy(dtype=float)
    close_op = df.loc[operable, "close"].to_numpy(dtype=float)
    n = len(idx_op)

    # True range calculado solo sobre barras operables (close previo operable).
    tr = np.empty(n, dtype=float)
    if n > 0:
        tr[0] = high_op[0] - low_op[0]
    for i in range(1, n):
        prev_close = close_op[i - 1]
        tr[i] = max(
            high_op[i] - low_op[i],
            abs(high_op[i] - prev_close),
            abs(low_op[i] - prev_close),
        )

    atr = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy()

    # nivel = maximo de los high de las ventana_toques barras operables
    # ANTERIORES a la barra en curso (shift(1) evita usar el high propio).
    level = (
        pd.Series(high_op)
        .shift(1)
        .rolling(ventana_toques, min_periods=ventana_toques)
        .max()
        .to_numpy()
    )

    return operable, idx_op, high_op, low_op, close_op, atr, level, n


def _compute_touches(high_op, level, atr, ventana_toques, n):
    touches = np.full(n, np.nan, dtype=float)
    for i in range(n):
        lvl = level[i]
        a = atr[i]
        if math.isnan(lvl) or math.isnan(a):
            continue
        band_low = lvl - 0.25 * a
        band_high = lvl
        start = i - ventana_toques
        if start < 0:
            start = 0
        last_touch = None
        count = 0
        for j in range(start, i):
            h = high_op[j]
            if band_low <= h <= band_high:
                if last_touch is None or (j - last_touch) >= 2:
                    count += 1
                last_touch = j
        touches[i] = count
    return touches


def indicators(df, ventana_toques, toques_min, max_barras):
    operable, idx_op, high_op, low_op, close_op, atr, level, n = _compute_base(
        df, ventana_toques
    )
    touches = _compute_touches(high_op, level, atr, ventana_toques, n)

    out = pd.DataFrame(
        index=df.index,
        columns=["atr14", "nivel", "toques", "umbral_entrada", "nivel_fallo"],
        dtype=float,
    )
    out.loc[idx_op, "atr14"] = atr
    out.loc[idx_op, "nivel"] = level
    out.loc[idx_op, "toques"] = touches
    out.loc[idx_op, "umbral_entrada"] = level + 0.20 * atr
    out.loc[idx_op, "nivel_fallo"] = level
    return out


def generate_signals(df, ventana_toques, toques_min, max_barras):
    operable, idx_op, high_op, low_op, close_op, atr, level, n = _compute_base(
        df, ventana_toques
    )
    touches = _compute_touches(high_op, level, atr, ventana_toques, n)

    entries_pos = []
    exits_pos = []

    position_open = False
    entry_level = None
    entry_pos = None

    for i in range(n - 1):
        if not position_open:
            lvl = level[i]
            a = atr[i]
            t = touches[i]
            if (
                not math.isnan(lvl)
                and not math.isnan(a)
                and not math.isnan(t)
                and close_op[i] > lvl + 0.20 * a
                and t >= toques_min
            ):
                e = i + 1
                entries_pos.append(e)
                position_open = True
                entry_level = lvl
                entry_pos = e
        else:
            if i >= entry_pos:
                bars_elapsed = i - entry_pos + 1
                cond_fail = close_op[i] < entry_level
                cond_time = bars_elapsed >= max_barras
                if cond_fail or cond_time:
                    x = i + 1
                    if x < n:
                        exits_pos.append(x)
                    position_open = False
                    entry_level = None
                    entry_pos = None

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if entries_pos:
        entries.loc[idx_op[entries_pos]] = True
    if exits_pos:
        exits.loc[idx_op[exits_pos]] = True

    return entries, exits