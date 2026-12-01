import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (8, 14, "int"),
    "rng_max": (1.3, 2.1, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, w, rng_max):
    tr = _true_range(df)
    atr20 = tr.rolling(20).mean()

    close_shift_w = df["close"].shift(w)
    atr20_prev = atr20.shift(w)

    magnitud = df["close"] - close_shift_w - 1.0 * atr20_prev

    tr_max_window = tr.rolling(w).max()
    textura = tr_max_window - rng_max * atr20_prev

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["tr"] = tr
    out["atr20_prev"] = atr20_prev
    out["close_shift_w"] = close_shift_w
    out["magnitud"] = magnitud
    out["tr_max_window"] = tr_max_window
    out["textura"] = textura
    return out


def generate_signals(df, w, rng_max):
    ind = indicators(df, w, rng_max)

    atr20_prev = ind["atr20_prev"]
    close_shift_w = ind["close_shift_w"]
    tr_max_window = ind["tr_max_window"]

    cond_magnitud = df["close"] >= (close_shift_w + 1.0 * atr20_prev)
    cond_textura = tr_max_window <= (rng_max * atr20_prev)

    valid = atr20_prev.notna() & close_shift_w.notna() & tr_max_window.notna()

    raw_signal = cond_magnitud & cond_textura & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour
    is_operable = hours.isin([4, 8, 12, 16, 20])

    in_position = False
    entry_price = None
    entry_atr = None
    bars_held = 0

    pending_entry = False
    pending_exit = False

    for i in range(n):
        # Primero ejecutar ordenes pendientes en apertura de barra operable
        if is_operable[i]:
            if pending_entry and not in_position:
                entries.iloc[i] = True
                in_position = True
                entry_price = df["open"].iloc[i]
                entry_atr = ind["atr20"].iloc[i] if not pd.isna(ind["atr20"].iloc[i]) else atr20_prev.iloc[i]
                bars_held = 0
                pending_entry = False
            elif pending_entry and in_position:
                # no reentrada mientras haya posicion, descartar orden pendiente
                pending_entry = False

            if pending_exit and in_position:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_atr = None
                bars_held = 0
                pending_exit = False

        # Si estamos en posicion, contar barras y evaluar salidas a cierre
        if in_position:
            bars_held += 1
            close_i = df["close"].iloc[i]

            cond_tiempo = bars_held >= 14
            cond_stop = (entry_atr is not None and not pd.isna(entry_atr) and
                         close_i < (entry_price - 2.0 * entry_atr))
            cond_objetivo = (entry_atr is not None and not pd.isna(entry_atr) and
                              close_i > (entry_price + 1.5 * entry_atr))

            if (cond_tiempo or cond_stop or cond_objetivo) and not pending_exit:
                pending_exit = True

        # Evaluar señal de entrada a cierre de esta barra (si no hay posicion y no hay orden pendiente)
        if not in_position and not pending_entry:
            if raw_signal.iloc[i]:
                pending_entry = True

    return entries, exits