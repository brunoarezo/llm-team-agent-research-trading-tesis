import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.15, 0.45, "float"),
    "n_vol": (5, 30, "int"),
    "vol_mult": (1.0, 2.0, "float"),
    "stop_pct": (0.01, 0.08, "float"),
    "barras_sesion": (4, 10, "int"),
}


def _session_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx)


def indicators(df, umbral_cierre, n_vol, vol_mult, stop_pct, barras_sesion):
    sesion = _session_id(df)
    grp = sesion.groupby(sesion)

    # posición de la barra dentro de la sesión (0-based), sin mirar al futuro
    pos_en_sesion = sesion.groupby(sesion).cumcount()

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    pos_cierre_en_rango = (df["close"] - df["low"]) / rng

    vol_media = df["volume"].rolling(n_vol, min_periods=n_vol).mean().shift(1)
    vol_ratio = df["volume"] / vol_media

    open_sesion = df.groupby(sesion)["open"].transform("first")
    ret_sesion_parcial = (df["close"] / open_sesion) - 1.0

    # última barra observada de cada sesión hasta el momento (se compara con barras_sesion)
    n_barras_sesion_hasta_ahora = pos_en_sesion + 1
    ultima_barra_sesion = n_barras_sesion_hasta_ahora >= barras_sesion

    out = pd.DataFrame(index=df.index)
    out["pos_en_sesion"] = pos_en_sesion
    out["pos_cierre_en_rango"] = pos_cierre_en_rango
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["ret_sesion_parcial"] = ret_sesion_parcial
    out["ultima_barra_sesion"] = ultima_barra_sesion.astype(float)
    out["primera_barra_sesion"] = (pos_en_sesion == 0).astype(float)
    return out


def generate_signals(df, umbral_cierre, n_vol, vol_mult, stop_pct, barras_sesion):
    ind = indicators(df, umbral_cierre, n_vol, vol_mult, stop_pct, barras_sesion)

    es_ultima_barra = ind["ultima_barra_sesion"] == 1.0
    es_primera_barra = ind["primera_barra_sesion"] == 1.0

    cierre_debil = ind["pos_cierre_en_rango"] < umbral_cierre
    sesion_negativa = ind["ret_sesion_parcial"] < 0.0
    volumen_alto = ind["vol_ratio"] > vol_mult

    entries = es_ultima_barra & cierre_debil & sesion_negativa & volumen_alto
    entries = entries.fillna(False)

    # salida en la primera barra de la sesión regular siguiente
    exits = es_primera_barra.fillna(False)

    # stop opcional: si la apertura de la barra siguiente a la entrada
    # cae por debajo de stop_pct desde el precio de entrada (close de la
    # barra de entrada), se fuerza salida en esa misma barra disponible.
    precio_entrada = df["close"].where(entries).ffill()
    hubo_entrada_pendiente = precio_entrada.notna() & (~exits)
    caida_desde_entrada = (df["open"] / precio_entrada) - 1.0
    stop_activado = hubo_entrada_pendiente & (caida_desde_entrada < -stop_pct)

    exits = (exits | stop_activado.fillna(False)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits