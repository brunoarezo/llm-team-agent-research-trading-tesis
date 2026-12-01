import numpy as np
import pandas as pd

PARAM_SPACE = {
    "caida_n": (2, 12, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "vol_n": (30, 300, "int"),
    "ma_n": (10, 80, "int"),
    "rec_frac": (0.2, 0.9, "float"),
}

HORA_INI = 21
HORA_FIN = 7
HORA_SALIDA = 8
HOLD_MAX = 12


def _in_window(idx_hour):
    if HORA_INI > HORA_FIN:
        return (idx_hour >= HORA_INI) | (idx_hour < HORA_FIN)
    else:
        return (idx_hour >= HORA_INI) & (idx_hour < HORA_FIN)


def indicators(df, caida_n, k_sigma, vol_n, ma_n, rec_frac):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    ret_ventana = np.log(close / close.shift(caida_n))
    ret_1 = log_ret
    sigma_ventana = ret_1.rolling(vol_n, min_periods=vol_n).std() * np.sqrt(caida_n)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    hours = pd.Series(df.index.hour, index=df.index)
    en_ventana = _in_window(hours)

    umbral_neg = -k_sigma * sigma_ventana

    out = pd.DataFrame(index=df.index)
    out["ret_ventana"] = ret_ventana
    out["sigma_ventana"] = sigma_ventana
    out["umbral_neg"] = umbral_neg
    out["ma"] = ma
    out["en_ventana"] = en_ventana.astype(float)
    out["hora"] = hours.astype(float)
    return out


def generate_signals(df, caida_n, k_sigma, vol_n, ma_n, rec_frac):
    close = df["close"]
    ind = indicators(df, caida_n, k_sigma, vol_n, ma_n, rec_frac)

    ret_ventana = ind["ret_ventana"]
    umbral_neg = ind["umbral_neg"]
    ma = ind["ma"]
    en_ventana = ind["en_ventana"].astype(bool)

    # Todas las señales se evalúan sobre la última barra CERRADA (shift(1)):
    # la barra actual solo determina la hora en la que se puede entrar.
    ret_prev = ret_ventana.shift(1)
    umbral_prev = umbral_neg.shift(1)
    close_prev = close.shift(1)
    ma_prev = ma.shift(1)

    caida_fuerte = ret_prev < umbral_prev
    sobre_ma = close_prev > ma_prev

    entries_bool = (en_ventana & caida_fuerte & sobre_ma).fillna(False)
    entries_bool = entries_bool.to_numpy()

    n = len(df)
    hours = df.index.hour.to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_close_ref = np.nan  # cierre en caida_n barras antes de la entrada
    min_desde_entrada = np.nan

    for i in range(n):
        if not in_pos:
            if entries_bool[i]:
                entries[i] = True
                in_pos = True
                entry_idx = i
                ref_idx = i - 1 - caida_n
                if ref_idx >= 0:
                    entry_close_ref = close_arr[i - 1]  # cierre última barra cerrada
                else:
                    entry_close_ref = close_arr[i]
                min_desde_entrada = close_arr[i]
        else:
            if close_arr[i] < min_desde_entrada:
                min_desde_entrada = close_arr[i]

            hold = i - entry_idx
            hora_actual = hours[i]

            caida_total = entry_close_ref - min_desde_entrada
            recuperado = close_arr[i] - min_desde_entrada
            recupero_frac = (recuperado >= rec_frac * caida_total) if caida_total > 0 else False

            salir_hora = hora_actual >= HORA_SALIDA and hora_actual < HORA_INI
            salir_forzado = hold >= HOLD_MAX

            if salir_hora or recupero_frac or salir_forzado:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                entry_close_ref = np.nan
                min_desde_entrada = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits