import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_pre": (2, 6, "int"),
    "umbral_desplazamiento": (0.5, 3.0, "float"),
    "rango_max": (1.5, 5.0, "float"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_barras_pre, umbral_desplazamiento, rango_max, hold_bars, stop_atr):
    atr_n = 14
    atr = _atr(df, atr_n)

    # Retorno acumulado de las n_barras_pre barras previas a la barra actual
    # (usa close.shift(n_barras_pre) hasta close.shift(1): todo pasado, sin la barra actual)
    close_prev = df["close"].shift(1)
    close_ref = df["close"].shift(1 + n_barras_pre)
    ret_pre = (close_prev - close_ref) / close_ref

    # Rango de sesion acumulado hasta la barra previa (rolling sobre ventana amplia
    # que cubre la sesion europea: se usa una ventana fija de barras pasadas,
    # sin mirar el futuro). Usamos una ventana de 16 barras de 30min (~8h) hasta t-1.
    session_window = 16
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)
    session_high = high_prev.rolling(session_window, min_periods=session_window).max()
    session_low = low_prev.rolling(session_window, min_periods=session_window).min()
    session_range = session_high - session_low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_pre"] = ret_pre
    out["session_range"] = session_range
    out["session_range_atr"] = session_range / atr
    out["desplazamiento_atr"] = ret_pre * close_ref / atr  # desplazamiento en unidades de ATR (aprox precio)
    out["umbral_desplazamiento"] = umbral_desplazamiento
    out["rango_max"] = rango_max
    out["hold_bars"] = hold_bars
    out["stop_atr"] = stop_atr
    return out


def generate_signals(df, n_barras_pre, umbral_desplazamiento, rango_max, hold_bars, stop_atr):
    ind = indicators(df, n_barras_pre, umbral_desplazamiento, rango_max, hold_bars, stop_atr)

    atr = ind["atr"]
    ret_pre = ind["ret_pre"]
    session_range_atr = ind["session_range_atr"]

    valid = atr.notna() & ret_pre.notna() & session_range_atr.notna() & (atr > 0)

    desplazamiento_bajista = ret_pre < -(umbral_desplazamiento * atr / df["close"].shift(1 + n_barras_pre))
    sin_expansion = session_range_atr < rango_max

    entries = valid & desplazamiento_bajista & sin_expansion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = atr.to_numpy()
    ret_pre_vals = ret_pre.to_numpy()

    tp_frac = 0.6  # fraccion fija del desplazamiento previo como objetivo de recuperacion (no es parametro libre: constante de diseno)

    for i in entry_idx:
        entry_price = close_vals[i]
        a = atr_vals[i]
        desplazamiento_precio = abs(ret_pre_vals[i]) * entry_price  # magnitud aproximada del movimiento previo en precio
        tp_price = entry_price + tp_frac * desplazamiento_precio
        stop_price = entry_price - stop_atr * a

        exit_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close_vals[j] >= tp_price or low_vals[j] <= stop_price:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits