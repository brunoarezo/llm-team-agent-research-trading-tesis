import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 6, "int"),
    "thr_z": (2.0, 3.0, "float"),
    "exit_z": (0.0, 0.5, "float"),
    "hold_mult": (2, 3, "int"),
}

REF_WINDOW = 24  # ventana fija del record, no es parametro


def _log_returns(df):
    close = df["close"]
    prev_close = close.shift(1)
    r = np.log(close / prev_close)
    return r


def indicators(df, k, thr_z, exit_z, hold_mult):
    r = _log_returns(df)

    # Empuje de k barras: suma de los k ultimos retornos hasta la barra t (cerrada)
    R_k = r.rolling(window=k, min_periods=k).sum()

    # Record de empuje sobre ventana de referencia fija de 24 barras anteriores a t
    # (no incluye la barra actual)
    prior_max = R_k.shift(1).rolling(window=REF_WINDOW, min_periods=REF_WINDOW).max()
    is_record = R_k > prior_max

    # s_prev: desviacion tipica muestral de las 24 barras que terminan en t-k,
    # bloque disjunto anterior al propio empuje de k barras.
    r_shifted = r.shift(k)
    s_prev = r_shifted.rolling(window=REF_WINDOW, min_periods=REF_WINDOW).std(ddof=1)

    sqrt_k = math.sqrt(k)
    denom = s_prev * sqrt_k
    z_k = pd.Series(np.where(denom > 0, R_k / denom, np.nan), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["R_k"] = R_k
    out["prior_max_R_k"] = prior_max
    out["is_record"] = is_record.astype(float)
    out["s_prev"] = s_prev
    out["z_k"] = z_k
    return out


def generate_signals(df, k, thr_z, exit_z, hold_mult):
    ind = indicators(df, k, thr_z, exit_z, hold_mult)
    is_record = ind["is_record"].fillna(0).astype(bool)
    z_k = ind["z_k"]
    s_prev = ind["s_prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_entry_cond = (
        is_record
        & (z_k >= thr_z)
        & s_prev.notna()
        & (s_prev > 0)
        & z_k.notna()
    )

    max_hold = int(hold_mult * k)

    in_position = False
    entry_idx = -1
    bars_held = 0

    z_vals = z_k.to_numpy()
    cond_vals = valid_entry_cond.to_numpy()

    i = 0
    pending_entry_signal_idx = None  # indice t donde se cumplio la condicion (señal detectada al cierre de t)

    for t in range(n):
        if in_position:
            bars_held += 1
            cur_z = z_vals[t]
            exhausted = (not np.isnan(cur_z)) and (cur_z < exit_z)
            time_stop = bars_held >= max_hold
            if exhausted or time_stop:
                exits.iloc[t] = True
                in_position = False
                bars_held = 0
                entry_idx = -1
        else:
            # Senal detectada al cierre de la barra t-1 dispara entrada en la barra t
            if pending_entry_signal_idx is not None and pending_entry_signal_idx == t - 1:
                entries.iloc[t] = True
                in_position = True
                bars_held = 0
                entry_idx = t
                pending_entry_signal_idx = None

        # Evaluar condicion de entrada al cierre de la barra t (si no estamos ya en posicion
        # o estamos a punto de salir en esta misma barra, de todas formas registramos la senal
        # para la proxima barra, respetando no reentrar mientras haya posicion abierta)
        if not in_position and cond_vals[t]:
            pending_entry_signal_idx = t

    return entries, exits