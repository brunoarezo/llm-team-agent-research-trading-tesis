import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_impulso": (2, 8, "int"),
    "k": (1.0, 3.0, "float"),
    "rechazo_frac": (0.1, 0.5, "float"),
    "m_atr": (0.5, 3.0, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, n_impulso, k, rechazo_frac, m_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close / close.shift(n_impulso) - 1.0
    std_ret = ret.rolling(250, min_periods=50).std()

    rango_barra = (high - low).replace(0.0, np.nan)
    pos_en_rango = (close - low) / rango_barra
    pos_en_rango = pos_en_rango.fillna(0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    umbral_entrada = -k * std_ret

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["std_ret"] = std_ret
    out["umbral_entrada"] = umbral_entrada
    out["pos_en_rango"] = pos_en_rango
    out["atr"] = atr
    return out


def generate_signals(df, n_impulso, k, rechazo_frac, m_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_impulso, k, rechazo_frac, m_atr, hold_max)

    ret = ind["ret"]
    std_ret = ind["std_ret"]
    pos_en_rango = ind["pos_en_rango"]
    atr = ind["atr"]

    cond_impulso = ret < (-k * std_ret)
    cond_rechazo = pos_en_rango >= rechazo_frac
    cond_valida = std_ret.notna() & atr.notna()

    entries = cond_impulso & cond_rechazo & cond_valida
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = 0.0
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            objetivo = precio_entrada + m_atr * atr_arr[i]
            tocado_objetivo = not np.isnan(objetivo) and close_arr[i] > objetivo
            tiempo_agotado = barras_en_posicion >= hold_max
            if tocado_objetivo or tiempo_agotado:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                precio_entrada = close_arr[i]
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits