import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (20, 300, "int"),
    "percentil_vol": (70, 98, "float"),
    "cierre_recupera_frac": (0.1, 0.9, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, ventana_vol, percentil_vol, cierre_recupera_frac, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(window=ventana_vol, min_periods=ventana_vol).std()

    umbral = rv.expanding(min_periods=ventana_vol).quantile(percentil_vol / 100.0)

    ma = close.rolling(window=ventana_vol, min_periods=ventana_vol).mean()

    rango = (high - low).replace(0, np.nan)
    recupera_frac = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["umbral_rv"] = umbral
    out["ma_close"] = ma
    out["recupera_frac"] = recupera_frac
    return out


def generate_signals(df, ventana_vol, percentil_vol, cierre_recupera_frac, hold_bars):
    ind = indicators(df, ventana_vol, percentil_vol, cierre_recupera_frac, hold_bars)
    close = df["close"]

    rv = ind["rv"]
    umbral = ind["umbral_rv"]
    ma = ind["ma_close"]
    recupera_frac = ind["recupera_frac"]

    cond_vol_alta = rv >= umbral
    cond_bajo_media = close < ma
    cond_recupera = recupera_frac >= cierre_recupera_frac

    senal_cruda = cond_vol_alta & cond_bajo_media & cond_recupera
    senal_cruda = senal_cruda.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            close_supera_media = (not pd.isna(ma.iloc[i])) and close.iloc[i] > ma.iloc[i]
            if close_supera_media or barras_en_posicion >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if i > 0 and senal_cruda.iloc[i - 1]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits