import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 20, "int"),
    "n_lenta": (20, 60, "int"),
    "k_kelt": (1.0, 3.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _ema(series, span):
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=n_atr, adjust=False, min_periods=n_atr).mean()


def indicators(df, n_rapida, n_lenta, k_kelt, n_atr):
    ema_rapida = _ema(df["close"], n_rapida)
    ema_lenta = _ema(df["close"], n_lenta)
    atr = _atr(df, n_atr)

    banda_inferior = ema_lenta - k_kelt * atr
    banda_invalidacion = banda_inferior - 0.5 * k_kelt * atr

    # pendiente de la EMA lenta: valor actual vs valor n_rapida barras atrás
    ema_lenta_pasada = ema_lenta.shift(n_rapida)
    pendiente_lenta = ema_lenta - ema_lenta_pasada

    vol_media = df["volume"].rolling(n_lenta, min_periods=n_lenta).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_rapida"] = ema_rapida
    out["ema_lenta"] = ema_lenta
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    out["banda_invalidacion"] = banda_invalidacion
    out["pendiente_lenta"] = pendiente_lenta
    out["vol_media"] = vol_media
    out["tendencia_alcista"] = (ema_rapida > ema_lenta) & (pendiente_lenta > 0)
    out["toco_banda_inferior"] = df["low"] <= banda_inferior
    out["volumen_bajo"] = df["volume"] < vol_media
    return out


def generate_signals(df, n_rapida, n_lenta, k_kelt, n_atr):
    ind = indicators(df, n_rapida, n_lenta, k_kelt, n_atr)

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["toco_banda_inferior"]
        & ind["volumen_bajo"]
    ).fillna(False)

    close = df["close"]
    ema_rapida = ind["ema_rapida"]
    banda_invalidacion = ind["banda_invalidacion"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    max_barras = 40

    cond_entrada_vals = condicion_entrada.to_numpy()
    close_vals = close.to_numpy()
    ema_rapida_vals = ema_rapida.to_numpy()
    banda_inval_vals = banda_invalidacion.to_numpy()

    for i in range(n):
        if not en_posicion:
            if cond_entrada_vals[i]:
                entries[i] = True
                en_posicion = True
                barra_entrada = i
        else:
            salida_tendencia = (
                not np.isnan(ema_rapida_vals[i]) and close_vals[i] > ema_rapida_vals[i]
            )
            salida_invalidacion = (
                not np.isnan(banda_inval_vals[i]) and close_vals[i] < banda_inval_vals[i]
            )
            salida_tiempo = (i - barra_entrada) >= max_barras

            if salida_tendencia or salida_invalidacion or salida_tiempo:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits