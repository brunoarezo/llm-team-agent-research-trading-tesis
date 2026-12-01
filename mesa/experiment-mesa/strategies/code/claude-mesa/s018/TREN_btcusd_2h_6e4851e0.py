import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w_s": (15, 90, "int"),
    "m_dn": (1.0, 2.6, "float"),
    "stop_atr": (1.2, 3.5, "float"),
}


def indicators(df, w_s, m_dn, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    # Desviacion tipica total de la ventana de w_s retornos
    sigma_tot = log_ret.rolling(w_s).std(ddof=0)

    # Semivolatilidad bajista cruda: raiz de la media de min(r,0)^2
    neg_ret_sq = (log_ret.clip(upper=0.0)) ** 2
    sigma_dn_cruda = np.sqrt(neg_ret_sq.rolling(w_s).mean())

    # Piso: la mitad de la desviacion total, evita explosion por casi-cero
    sigma_dn = sigma_dn_cruda.where(sigma_dn_cruda >= 0.5 * sigma_tot, 0.5 * sigma_tot)

    # Conteo de retornos negativos en la ventana (condicion de validez)
    neg_count = (log_ret < 0).rolling(w_s).sum()

    # Retorno de la ventana completa: log(close_t / close_{t-w_s})
    window_ret = np.log(close / close.shift(w_s))

    denom = sigma_dn * math.sqrt(w_s)
    t_dn = window_ret / denom.replace(0.0, np.nan)

    # ATR de 20 barras (rango verdadero medio)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma_tot"] = sigma_tot
    out["sigma_dn_cruda"] = sigma_dn_cruda
    out["sigma_dn"] = sigma_dn
    out["neg_count"] = neg_count
    out["window_ret"] = window_ret
    out["t_dn"] = t_dn
    out["atr20"] = atr20

    return out


def generate_signals(df, w_s, m_dn, stop_atr):
    ind = indicators(df, w_s, m_dn, stop_atr)

    t_dn = ind["t_dn"]
    neg_count = ind["neg_count"]
    atr20 = ind["atr20"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0

    valid_window = neg_count >= 3
    raw_entry_cond = (t_dn >= m_dn) & valid_window & t_dn.notna()

    # Descartar senales nacidas en la barra de las 00:00 (no se trasladan)
    entry_cond = raw_entry_cond & (~is_midnight)

    in_position = False
    entry_idx = None
    atr_entry = np.nan
    running_max_close = -np.inf

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    atr20_vals = atr20.values
    is_midnight_vals = is_midnight

    i = 0
    while i < n:
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                atr_entry = atr20_vals[i]
                running_max_close = close_vals[i]
        else:
            running_max_close = max(running_max_close, close_vals[i])
            bars_held = i - entry_idx

            stop_hit = (not np.isnan(atr_entry)) and (
                close_vals[i] <= running_max_close - stop_atr * atr_entry
            )
            time_hit = bars_held >= 24

            should_exit = stop_hit or time_hit

            if should_exit:
                exit_i = i
                # Si la barra de salida es la de las 00:00, se sale en la siguiente
                if is_midnight_vals[exit_i] and exit_i + 1 < n:
                    exit_i = exit_i + 1
                    # mantener seguimiento del maximo hasta la barra real de salida
                    running_max_close = max(running_max_close, close_vals[exit_i])
                exits.iloc[exit_i] = True
                in_position = False
                entry_idx = None
                atr_entry = np.nan
                running_max_close = -np.inf
                i = exit_i
        i += 1

    return entries, exits