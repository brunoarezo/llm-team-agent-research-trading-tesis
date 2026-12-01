import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_intradia": (-3.0, 3.0, "float"),
    "ma_len": (10, 250, "int"),
}


def indicators(df, umbral_intradia, ma_len):
    open_ = df["open"]
    close = df["close"]

    retorno_intradia_pct = (close - open_) / open_ * 100.0
    media_close = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["retorno_intradia_pct"] = retorno_intradia_pct
    out["media_close"] = media_close
    out["dist_media_pct"] = (close - media_close) / media_close * 100.0
    return out


def generate_signals(df, umbral_intradia, ma_len):
    ind = indicators(df, umbral_intradia, ma_len)

    retorno_intradia_pct = ind["retorno_intradia_pct"]
    media_close = ind["media_close"]
    close = df["close"]

    condicion_cierre_debil = retorno_intradia_pct < umbral_intradia
    condicion_tendencia = close > media_close

    entries = (condicion_cierre_debil & condicion_tendencia).fillna(False)

    # Salir en la barra siguiente a cada entrada (primera barra de la sesión
    # siguiente), sin usar información futura: el shift(1) de la señal de
    # entrada marca la barra posterior a aquella en la que se activó.
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits