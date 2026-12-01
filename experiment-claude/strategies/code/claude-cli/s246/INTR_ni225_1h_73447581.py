import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ref": (10, 12, "int"),
    "hora_salida": (14, 16, "int"),
    "k_umbral": (0.1, 1.5, "float"),
    "n_atr": (5, 30, "int"),
    "n_med": (10, 40, "int"),
}


def _session_date(idx):
    return idx.normalize()


def indicators(df, hora_ref, hora_salida, k_umbral, n_atr, n_med):
    sess = _session_date(df.index)
    hours = df.index.hour

    # Primer open del dia (fecha en curso, sin usar datos futuros)
    open_dia = df.groupby(sess)["open"].transform("first")

    # ATR clasico
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Retorno del bloque matinal: solo definido en la barra hora_ref,
    # calculado con el open del dia y el close de la barra hora_ref actual.
    ret_manana = pd.Series(np.nan, index=df.index)
    mask_ref = hours == hora_ref
    ret_manana[mask_ref] = (df.loc[mask_ref, "close"] / open_dia[mask_ref] - 1.0)
    # Propagar hacia adelante dentro del mismo dia (valor ya cerrado, conocido
    # desde el cierre de la barra hora_ref en adelante).
    ret_manana = ret_manana.groupby(sess).ffill()

    # Volumen acumulado del bloque matinal (desde el inicio del dia hasta
    # e incluyendo la barra hora_ref), tambien fijado en esa barra y propagado.
    vol_acum_dia = df.groupby(sess)["volume"].cumsum()
    vol_manana = pd.Series(np.nan, index=df.index)
    vol_manana[mask_ref] = vol_acum_dia[mask_ref]
    vol_manana = vol_manana.groupby(sess).ffill()

    # Mediana movil de ese volumen matinal, usando solo valores de dias
    # anteriores ya cerrados (un valor por dia, en la barra hora_ref).
    vol_manana_diario = vol_manana[mask_ref]
    vol_mediana_diaria = vol_manana_diario.rolling(n_med, min_periods=n_med).median()
    vol_mediana_diaria_prev = vol_mediana_diaria.shift(1)
    vol_mediana = pd.Series(np.nan, index=df.index)
    vol_mediana[mask_ref] = vol_mediana_diaria_prev
    vol_mediana = vol_mediana.groupby(sess).ffill()

    umbral_ret = k_umbral * atr / df["close"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["open_dia"] = open_dia
    out["ret_manana"] = ret_manana
    out["umbral_ret"] = umbral_ret
    out["vol_manana"] = vol_manana
    out["vol_mediana"] = vol_mediana
    out["hours"] = hours
    return out


def generate_signals(df, hora_ref, hora_salida, k_umbral, n_atr, n_med):
    ind = indicators(df, hora_ref, hora_salida, k_umbral, n_atr, n_med)
    sess = _session_date(df.index)
    hours = df.index.hour

    cond_ret = ind["ret_manana"] > ind["umbral_ret"]
    cond_vol = ind["vol_manana"] > ind["vol_mediana"]
    cond_valid = ind["ret_manana"].notna() & ind["umbral_ret"].notna() & ind["vol_mediana"].notna()

    entries_bruto = (hours == hora_ref) & cond_ret & cond_vol & cond_valid

    # Solo la primera entrada valida por dia (la barra hora_ref es unica,
    # pero se protege por si el timeframe genera duplicados de hora).
    entries = entries_bruto & (~entries_bruto.groupby(sess).apply(
        lambda s: s.cumsum().shift(1).fillna(0) > 0
    ).reset_index(level=0, drop=True))

    # Precio de entrada y ATR de referencia, propagados desde la barra de entrada.
    precio_entrada = pd.Series(np.nan, index=df.index)
    precio_entrada[entries] = df.loc[entries, "close"]
    precio_entrada = precio_entrada.groupby(sess).ffill()

    atr_entrada = pd.Series(np.nan, index=df.index)
    atr_entrada[entries] = ind.loc[entries, "atr"]
    atr_entrada = atr_entrada.groupby(sess).ffill()

    en_posicion = entries.groupby(sess).cumsum().astype(bool)

    stop_umbral = precio_entrada - 1.0 * atr_entrada
    cond_stop = en_posicion & (df["close"] < stop_umbral)
    cond_hora_salida = en_posicion & (hours == hora_salida)

    exits = (cond_stop | cond_hora_salida) & precio_entrada.notna()

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits