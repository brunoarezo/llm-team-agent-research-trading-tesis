import pandas as pd
import numpy as np

# Parámetros libres: cada uno mueve entradas y/o salidas (ver comentarios).
PARAM_SPACE = {
    "gap_k": (0.15, 2.0, "float"),      # umbral del hueco, en múltiplos de ATR normalizado
    "atr_n": (5, 30, "int"),            # periodo del ATR (1h) usado para normalizar el hueco
    "rej_frac": (0.1, 0.9, "float"),    # fracción mínima del rango verdadero rechazada al alza
    "hold_max": (2, 8, "int"),          # barras máximas en posición antes de forzar salida
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, gap_k, atr_n, rej_frac, hold_max):
    close = df["close"]
    low = df["low"]
    hour = df.index.hour

    tr = _true_range(df)
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    # Cierre de referencia: último close observado con hora < 8 CET (contado
    # aún no abrió), propagado hacia adelante de forma causal (ffill puro,
    # sin bfill). Se mantiene constante hasta la próxima madrugada.
    pre_mask = hour < 8
    ref_close = close.where(pre_mask).ffill()

    # Barra de apertura de contado: cubre 09:00-10:00 CET, cierra a las 10:00.
    session_open_mask = hour == 9

    gap_log = pd.Series(np.nan, index=df.index)
    valid = session_open_mask & ref_close.notna() & (ref_close > 0) & (close > 0)
    gap_log[valid] = np.log(close[valid]) - np.log(ref_close[valid])

    atr_norm = atr / ref_close.replace(0, np.nan)  # ATR como fracción del precio de referencia
    gap_units = gap_log / atr_norm                 # hueco medido en unidades de ATR

    rng = tr.replace(0, np.nan)
    rej_ratio = (close - low) / rng  # dónde cerró la barra dentro de su rango verdadero

    out = pd.DataFrame(
        {
            "ref_close": ref_close,
            "atr": atr,
            "atr_norm": atr_norm,
            "gap_log": gap_log,
            "gap_units": gap_units,
            "rej_ratio": rej_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_k, atr_n, rej_frac, hold_max):
    ind = indicators(df, gap_k, atr_n, rej_frac, hold_max)

    close = df["close"]
    hour = df.index.hour

    ref_close = ind["ref_close"]
    gap_units = ind["gap_units"]
    rej_ratio = ind["rej_ratio"]

    session_open_mask = hour == 9   # barra 09:00-10:00 (se evalúa/entra a su cierre)
    session_close_mask = hour == 16  # barra 16:00-17:00 (cierra a las 17:00 CET)

    cond_gap = gap_units < -gap_k                 # hueco bajista relevante
    cond_rej = rej_ratio >= rej_frac               # absorción: cerró cerca de su máximo
    cond_not_closed = close < ref_close            # el hueco sigue abierto

    raw_entry = (session_open_mask & cond_gap & cond_rej & cond_not_closed).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    hold_max_int = int(hold_max)

    close_vals = close.values
    ref_close_vals = ref_close.values
    raw_entry_vals = raw_entry.values
    session_close_vals = session_close_mask

    n = len(df)
    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            rc = ref_close_vals[i]
            cond_recovered = (not np.isnan(rc)) and (c >= rc)
            cond_session_end = bool(session_close_vals[i])
            cond_max_hold = bars_held >= hold_max_int
            if cond_recovered or cond_session_end or cond_max_hold:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits