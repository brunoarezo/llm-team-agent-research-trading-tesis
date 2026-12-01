import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (10, 60, "int"),
    "ventana_percentil": (60, 400, "int"),
    "percentil_vol": (50.0, 90.0, "float"),
    "ventana_tendencia": (20, 150, "int"),
}


def indicators(df, ventana_vol, ventana_percentil, percentil_vol, ventana_tendencia):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_realizada = log_ret.rolling(window=ventana_vol).std()

    umbral_vol = vol_realizada.rolling(window=ventana_percentil).quantile(
        percentil_vol / 100.0
    )

    sma_tendencia = close.rolling(window=ventana_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_realizada"] = vol_realizada
    out["umbral_vol"] = umbral_vol
    out["sma_tendencia"] = sma_tendencia
    return out


def generate_signals(df, ventana_vol, ventana_percentil, percentil_vol, ventana_tendencia):
    ind = indicators(df, ventana_vol, ventana_percentil, percentil_vol, ventana_tendencia)

    close = df["close"]
    vol_realizada = ind["vol_realizada"]
    umbral_vol = ind["umbral_vol"]
    sma_tendencia = ind["sma_tendencia"]

    vol_baja = vol_realizada < umbral_vol
    sobre_tendencia = close > sma_tendencia
    bajo_tendencia = close < sma_tendencia
    vol_alta = vol_realizada > umbral_vol

    condiciones_validas = vol_realizada.notna() & umbral_vol.notna() & sma_tendencia.notna()

    entries = vol_baja & sobre_tendencia & condiciones_validas
    exits = (vol_alta | bajo_tendencia) & condiciones_validas

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits