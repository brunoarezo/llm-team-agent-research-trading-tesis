import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (10, 200, "int"),
    "z_lo": (0.5, 3.0, "float"),
    "w_band": (0.5, 3.0, "float"),
}


def _compute_core(df, m):
    close = df["close"]
    log_close = np.log(close)

    # M[t] = media de close[t-1..t-m] (ventana cerrada, no incluye la barra actual)
    M = close.shift(1).rolling(window=m, min_periods=m).mean()

    # x[t] = log(close[t]) - log(M[t])
    x = log_close - np.log(M)

    # s[t] = desviacion tipica de x[t-1..t-250], ventana constante 250
    s = x.shift(1).rolling(window=250, min_periods=250).std(ddof=0)

    # z[t] = x[t] / s[t]
    z = x / s

    return M, x, s, z


def indicators(df, m, z_lo, w_band):
    M, x, s, z = _compute_core(df, m)

    out = pd.DataFrame(index=df.index)
    out["M"] = M
    out["x"] = x
    out["s"] = s
    out["z"] = z
    out["z_lo_level"] = -z_lo
    out["z_band_top_level"] = -(z_lo + w_band)
    return out


def generate_signals(df, m, z_lo, w_band):
    close = df["close"]
    M, x, s, z = _compute_core(df, m)

    hour = df.index.hour
    allowed_hour = hour.isin([12, 16, 20])

    # Entrada: z[t] <= -z_lo  (suelo) y z[t] >= -(z_lo + w_band) (techo, reingreso permitido)
    floor_cond = z <= -z_lo
    top_cond = z >= -(z_lo + w_band)

    entries_raw = floor_cond & top_cond & allowed_hour
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    m_e = m
    B = 0.0

    z_vals = z.to_numpy()
    close_vals = close.to_numpy()
    M_vals = M.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()
    hour_vals = hour.to_numpy()

    pending_exit = False  # exit condition triggered but barra 00:00, deferir

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                m_e = m
                B = -(z_lo + w_band + 1.5)
                pending_exit = False
        else:
            zt = z_vals[i]
            closet = close_vals[i]
            Mt = M_vals[i]
            bars_held = i - entry_idx

            cond_revert = (not np.isnan(Mt)) and (closet >= Mt)
            cond_break = (not np.isnan(zt)) and (zt <= B)
            cond_budget = bars_held >= min(m_e, 60)

            exit_trigger = pending_exit or cond_revert or cond_break or cond_budget

            if exit_trigger:
                if hour_vals[i] == 0:
                    # diferir al cierre de la barra siguiente
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False

    return entries, exits