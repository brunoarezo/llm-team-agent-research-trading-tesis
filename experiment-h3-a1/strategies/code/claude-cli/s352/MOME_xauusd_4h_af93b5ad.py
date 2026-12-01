import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (150, 350, "int"),
    "m_pendiente": (20, 80, "int"),
    "p_corta": (10, 35, "int"),
    "hold_max": (20, 60, "int"),
}


def indicators(df, n_larga, m_pendiente, p_corta, hold_max):
    close = df["close"]

    ma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    ma_larga_prev = ma_larga.shift(m_pendiente)
    ma_corta = close.rolling(window=p_corta, min_periods=p_corta).mean()

    pendiente_larga = ma_larga - ma_larga_prev
    estado_alcista = (close > ma_larga) & (pendiente_larga > 0)

    debajo_corta_prev = (close.shift(1) < ma_corta.shift(1))
    cruce_arriba_corta = (close > ma_corta) & debajo_corta_prev

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_larga_prev"] = ma_larga_prev
    out["pendiente_larga"] = pendiente_larga
    out["ma_corta"] = ma_corta
    out["estado_alcista"] = estado_alcista.astype(float)
    out["cruce_arriba_corta"] = cruce_arriba_corta.astype(float)

    return out


def generate_signals(df, n_larga, m_pendiente, p_corta, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_larga, m_pendiente, p_corta, hold_max)
    ma_larga = ind["ma_larga"]
    ma_corta = ind["ma_corta"]
    estado_alcista = ind["estado_alcista"].astype(bool)
    cruce_arriba_corta = ind["cruce_arriba_corta"].astype(bool)

    entradas_raw = estado_alcista & cruce_arriba_corta

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    under_corta_flag = False

    close_vals = close.values
    ma_corta_vals = ma_corta.values
    ma_larga_vals = ma_larga.values
    entradas_vals = entradas_raw.values

    valid_start = max(n_larga, m_pendiente, p_corta) + 1

    for i in range(n):
        if i < valid_start:
            continue

        if not in_position:
            if entradas_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                under_corta_flag = False
        else:
            cond_larga = (not np.isnan(ma_larga_vals[i])) and (close_vals[i] < ma_larga_vals[i])

            cruza_bajo_corta_ahora = (not np.isnan(ma_corta_vals[i])) and (close_vals[i] < ma_corta_vals[i])

            cond_corta_confirmada = under_corta_flag and cruza_bajo_corta_ahora

            cond_hold = (i - entry_idx) >= hold_max

            if cond_corta_confirmada or cond_larga or cond_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                under_corta_flag = False
            else:
                under_corta_flag = cruza_bajo_corta_ahora

    return entries, exits