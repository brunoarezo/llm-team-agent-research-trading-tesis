import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_bajistas": (2, 5, "int"),
    "atr_n": (7, 21, "int"),
    "k": (0.3, 2.0, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_max": (3, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_bajistas, atr_n, k, vol_mult, hold_max):
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Barra bajista: cierre por debajo de su apertura
    bajista = (close < open_).astype(int)

    # Racha actual de barras bajistas consecutivas (incluye la barra actual)
    grp = (bajista == 0).cumsum()
    racha_bajista = bajista.groupby(grp).cumsum()

    # Retorno de cada barra individual (close - open), acumulado sobre la racha
    ret_barra = close - open_
    ret_racha = ret_barra.groupby(grp).cumsum()
    # Cuando la racha se rompe (bajista==0), el retorno acumulado de la racha no aplica
    ret_racha = ret_racha.where(bajista == 1, 0.0)

    # Volumen de tics: usamos la propia columna volume como proxy del conteo de tics
    vol_media = df["volume"].rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = df["volume"] / vol_media

    umbral_ret = -k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["racha_bajista"] = racha_bajista
    out["ret_racha"] = ret_racha
    out["umbral_ret"] = umbral_ret
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["condicion_racha"] = racha_bajista >= n_bajistas
    out["condicion_ret"] = ret_racha < umbral_ret
    out["condicion_vol"] = vol_ratio > vol_mult
    out["senal_entrada_bruta"] = (
        out["condicion_racha"] & out["condicion_ret"] & out["condicion_vol"]
    )
    return out


def generate_signals(df, n_bajistas, atr_n, k, vol_mult, hold_max):
    n = len(df)
    ind = indicators(df, n_bajistas, atr_n, k, vol_mult, hold_max)

    idx = df.index
    fechas = idx.normalize() if hasattr(idx, "normalize") else pd.Series(idx).dt.normalize()
    fechas = pd.Series(fechas, index=idx)

    # Posición de cada barra dentro de su sesión (día de contado)
    pos_en_sesion = fechas.groupby(fechas).cumcount()
    tam_sesion = fechas.groupby(fechas).transform("size")
    es_primera_barra = pos_en_sesion == 0
    es_ultima_barra = pos_en_sesion == (tam_sesion - 1)

    high = df["high"].values
    close = df["close"].values
    senal_bruta = ind["senal_entrada_bruta"].values
    fechas_arr = fechas.values
    primera_arr = es_primera_barra.values
    ultima_arr = es_ultima_barra.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    high_entrada = np.nan
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            fin_por_precio = close[i] > high_entrada
            fin_por_tiempo = barras_en_pos >= hold_max
            fin_por_sesion = ultima_arr[i] or (
                i + 1 < n and fechas_arr[i + 1] != fechas_arr[barra_entrada]
            )
            if fin_por_precio or fin_por_tiempo or fin_por_sesion:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1
                high_entrada = np.nan
                barras_en_pos = 0
            continue

        # Solo se puede entrar en barras que no sean ni la primera ni la
        # última de su sesión, con la barra ya cerrada (sin lookahead).
        if primera_arr[i] or ultima_arr[i]:
            continue

        if senal_bruta[i]:
            entries[i] = True
            en_posicion = True
            barra_entrada = i
            high_entrada = high[i]
            barras_en_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits