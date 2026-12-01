import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 12, "int"),
    "atr_n": (5, 30, "int"),
    "caida_atr": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, n_barras, atr_n, caida_atr, vol_mult, hold_max):
    atr = _atr(df, atr_n)

    ret_acum = df["close"] - df["close"].shift(n_barras)
    caida_norm = ret_acum / atr

    vol_media = df["volume"].rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = df["volume"] / vol_media

    max_prev = df["close"].shift(1).rolling(n_barras, min_periods=n_barras).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_norm"] = caida_norm
    out["vol_ratio"] = vol_ratio
    out["max_prev_nbarras"] = max_prev
    return out


def generate_signals(df, n_barras, atr_n, caida_atr, vol_mult, hold_max):
    ind = indicators(df, n_barras, atr_n, caida_atr, vol_mult, hold_max)

    # Todo evaluado sobre la última barra CERRADA: se desplaza 1 para
    # decidir la señal que rige la barra actual.
    caida_norm_cerrada = ind["caida_norm"].shift(1)
    vol_ratio_cerrada = ind["vol_ratio"].shift(1)
    max_prev_cerrado = ind["max_prev_nbarras"].shift(1)
    close_cerrado = df["close"].shift(1)

    condicion_desplome = caida_norm_cerrada < -caida_atr
    condicion_volumen = vol_ratio_cerrada > vol_mult

    entries = (condicion_desplome & condicion_volumen).fillna(False)

    # Salida por reversión: el cierre (ya cerrado, conocido en la barra
    # actual) supera el máximo previo a la entrada.
    salida_reversion = (close_cerrado > max_prev_cerrado).fillna(False)

    # Salida forzosa por tiempo: se cuentan barras desde cada entrada.
    n = len(df)
    entries_idx = np.flatnonzero(entries.to_numpy())
    salida_tiempo = np.zeros(n, dtype=bool)
    for i in entries_idx:
        limite = i + hold_max
        if limite < n:
            salida_tiempo[limite] = True
    salida_tiempo = pd.Series(salida_tiempo, index=df.index)

    exits = (salida_reversion | salida_tiempo).fillna(False)

    return entries, exits