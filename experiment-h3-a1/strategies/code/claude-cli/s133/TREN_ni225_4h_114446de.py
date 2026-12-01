import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "pendiente_n": (3, 20, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "atr_n": (10, 30, "int"),
}


def indicators(df, ma_rapida, ma_lenta, pendiente_n, k_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    media_rapida = close.rolling(ma_rapida).mean()
    media_lenta = close.rolling(ma_lenta).mean()
    pendiente_lenta = media_lenta - media_lenta.shift(pendiente_n)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    stop_tendencia = media_lenta - k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["media_rapida"] = media_rapida
    out["media_lenta"] = media_lenta
    out["pendiente_lenta"] = pendiente_lenta
    out["atr"] = atr
    out["stop_tendencia"] = stop_tendencia
    return out


def generate_signals(df, ma_rapida, ma_lenta, pendiente_n, k_atr, atr_n):
    ind = indicators(df, ma_rapida, ma_lenta, pendiente_n, k_atr, atr_n)
    close = df["close"]

    media_rapida = ind["media_rapida"]
    media_lenta = ind["media_lenta"]
    pendiente_lenta = ind["pendiente_lenta"]
    stop_tendencia = ind["stop_tendencia"]

    condicion_tendencia = (
        (media_rapida > media_lenta)
        & (pendiente_lenta > 0)
        & (close > media_rapida)
        & (close > media_lenta)
    )

    condicion_previa = condicion_tendencia.shift(1).fillna(False)
    primer_cumplimiento = condicion_tendencia & (~condicion_previa)

    entries = primer_cumplimiento.shift(1).fillna(False).astype(bool)

    cruce_bajista = (media_rapida < media_lenta) & (
        media_rapida.shift(1) >= media_lenta.shift(1)
    )
    stop_activado = close < stop_tendencia

    exits_raw = cruce_bajista | stop_activado
    exits = exits_raw.shift(1).fillna(False).astype(bool)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits