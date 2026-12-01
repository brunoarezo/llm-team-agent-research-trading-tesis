import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 40, "int"),
    "n_tendencia": (80, 250, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "atr_mult": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_media, n_tendencia, z_entrada, atr_mult, stop_atr):
    close = df["close"]

    media = close.rolling(n_media, min_periods=n_media).mean()
    desv = close.rolling(n_media, min_periods=n_media).std()
    z = (close - media) / desv.replace(0, np.nan)

    media_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    tendencia_alcista = close > media_tendencia

    n_atr = 14
    atr = _atr(df, n_atr)
    prev_close = close.shift(1)
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    rango_amplio = true_range > (atr_mult * atr)

    hora = df.index.hour
    ventana_liquidez = pd.Series(
        (hora >= 7) & (hora <= 16), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["z"] = z
    out["media"] = media
    out["desv"] = desv
    out["media_tendencia"] = media_tendencia
    out["tendencia_alcista"] = tendencia_alcista
    out["atr"] = atr
    out["true_range"] = true_range
    out["rango_amplio"] = rango_amplio
    out["ventana_liquidez"] = ventana_liquidez
    return out


def generate_signals(df, n_media, n_tendencia, z_entrada, atr_mult, stop_atr):
    ind = indicators(df, n_media, n_tendencia, z_entrada, atr_mult, stop_atr)
    close = df["close"]
    low = df["low"]

    condicion_entrada = (
        (ind["z"] <= -z_entrada)
        & ind["tendencia_alcista"]
        & ind["rango_amplio"]
        & ind["ventana_liquidez"]
    )

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    media_vals = ind["media"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    cond_vals = condicion_entrada.to_numpy()

    hold_max = 48

    en_posicion = False
    barra_entrada = -1
    stop_nivel = np.nan

    for i in range(n):
        if not en_posicion:
            if cond_vals[i] and not np.isnan(media_vals[i]) and not np.isnan(atr_vals[i]):
                entradas[i] = True
                en_posicion = True
                barra_entrada = i
                stop_nivel = low_vals[i] - stop_atr * atr_vals[i]
        else:
            reversion_completa = (not np.isnan(media_vals[i])) and (close_vals[i] > media_vals[i])
            tiempo_agotado = (i - barra_entrada) >= hold_max
            stop_tocado = close_vals[i] < stop_nivel

            if reversion_completa or tiempo_agotado or stop_tocado:
                salidas[i] = True
                en_posicion = False
                barra_entrada = -1
                stop_nivel = np.nan

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas