import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_rev": (2.0, 4.0, "float"),
    "k_vol": (1.0, 1.25, "float"),
    "hold_min": (3, 8, "int"),
    "hold_max": (8, 20, "int"),
}


def indicators(df, d_rev, k_vol, hold_min, hold_max):
    close = df["close"]
    r = np.log(close / close.shift(1))

    s48 = r.rolling(48).std()
    s12 = r.rolling(12).std()
    m24 = close.rolling(24).mean()

    conceder = (m24 - close) / (s48 * close)
    ratio_vol = s12 / s48

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["s48"] = s48
    out["s12"] = s12
    out["m24"] = m24
    out["conceder"] = conceder
    out["ratio_vol"] = ratio_vol
    out["hora"] = df.index.hour

    return out


def generate_signals(df, d_rev, k_vol, hold_min, hold_max):
    ind = indicators(df, d_rev, k_vol, hold_min, hold_max)

    close = df["close"]
    m24 = ind["m24"]
    conceder = ind["conceder"]
    ratio_vol = ind["ratio_vol"]
    hora = ind["hora"]

    cond_entry_raw = (conceder >= d_rev) & (ratio_vol >= k_vol)
    cond_entry_raw = cond_entry_raw.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_entry_arr = cond_entry_raw.to_numpy()
    hora_arr = hora.to_numpy()
    close_arr = close.to_numpy()
    m24_arr = m24.to_numpy()

    in_position = False
    t_entrada = -1

    for t in range(n):
        if not in_position:
            if cond_entry_arr[t] and hora_arr[t] != 0:
                entries[t] = True
                in_position = True
                t_entrada = t
        else:
            bars_held = t - t_entrada
            if bars_held >= hold_min:
                reversion_ok = (not np.isnan(m24_arr[t])) and (
                    close_arr[t] >= m24_arr[t] * (1 + 0.005)
                )
                plazo_agotado = bars_held >= hold_max
                salir = reversion_ok or plazo_agotado

                if salir:
                    if hora_arr[t] == 0:
                        continue
                    exits[t] = True
                    in_position = False
                    t_entrada = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s