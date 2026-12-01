import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_caida": (0.005, 0.04, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "ventana_vol": (5, 40, "int"),
    "hold_bars": (1, 6, "int"),
    "pos_rango": (0.2, 0.5, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_caida, mult_vol, ventana_vol, hold_bars, pos_rango):
    session = _session_id(df.index)

    open_sesion = df.groupby(session)["open"].transform("first")
    ret_sesion = df["close"] / open_sesion - 1.0

    high_sesion_acum = df.groupby(session)["high"].cummax()
    low_sesion_acum = df.groupby(session)["low"].cummin()
    rango_sesion_acum = (high_sesion_acum - low_sesion_acum).replace(0, np.nan)
    pos_en_rango = (df["close"] - low_sesion_acum) / rango_sesion_acum

    vol_media = df["volume"].rolling(ventana_vol, min_periods=ventana_vol).mean()
    vol_media_prev = vol_media.shift(1)
    vol_prev = df["volume"].shift(1)
    ratio_vol_prev = vol_prev / vol_media_prev

    es_ultima_barra = session != session.shift(-1)
    es_ultima_barra = es_ultima_barra.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session.astype(str)
    out["ret_sesion"] = ret_sesion
    out["pos_en_rango"] = pos_en_rango
    out["ratio_vol_prev"] = ratio_vol_prev
    out["es_ultima_barra"] = es_ultima_barra
    out["high_sesion_acum"] = high_sesion_acum
    return out


def generate_signals(df, umbral_caida, mult_vol, ventana_vol, hold_bars, pos_rango):
    ind = indicators(df, umbral_caida, mult_vol, ventana_vol, hold_bars, pos_rango)

    cond_caida = ind["ret_sesion"] < -umbral_caida
    cond_vol = ind["ratio_vol_prev"] > mult_vol
    cond_posicion = ind["pos_en_rango"] < pos_rango

    entries = ind["es_ultima_barra"] & cond_caida & cond_vol & cond_posicion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    high_array = df["high"].to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        salida_idx = min(target, n - 1)

        high_sesion_entrada = ind["high_sesion_acum"].iloc[i]
        barrera_superada = False
        for j in range(i + 1, min(target, n - 1) + 1):
            if high_array[j] > high_sesion_entrada:
                salida_idx = j
                barrera_superada = True
                break

        if not barrera_superada:
            salida_idx = min(target, n - 1)

        exits.iloc[salida_idx] = True

    return entries, exits