import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (10, 60, "int"),
    "umbral_expansion": (1.3, 2.8, "float"),
    "umbral_decaimiento": (0.5, 1.1, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, ventana_rango, umbral_expansion, umbral_decaimiento, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_media = tr.rolling(window=ventana_rango, min_periods=ventana_rango).mean()
    tr_norm = tr / tr_media

    rango_barra = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango_barra
    posicion_cierre = posicion_cierre.fillna(0.0)

    ret = close.pct_change()
    vol_corta = ret.rolling(window=3, min_periods=3).std()
    vol_precedente = vol_corta.shift(3)

    tr_norm_prev = tr_norm.shift(1)
    posicion_cierre_prev = posicion_cierre.shift(1)
    vol_corta_prev = vol_corta.shift(1)
    vol_precedente_prev = vol_precedente.shift(1)

    out = pd.DataFrame(
        {
            "tr": tr,
            "tr_media": tr_media,
            "tr_norm": tr_norm,
            "tr_norm_prev": tr_norm_prev,
            "posicion_cierre_prev": posicion_cierre_prev,
            "vol_corta_prev": vol_corta_prev,
            "vol_precedente_prev": vol_precedente_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_rango, umbral_expansion, umbral_decaimiento, hold_bars):
    ind = indicators(df, ventana_rango, umbral_expansion, umbral_decaimiento, hold_bars)

    expansion_agotada = ind["tr_norm_prev"] >= umbral_expansion
    cierre_tercio_alto = ind["posicion_cierre_prev"] >= 0.66
    vol_decayendo = ind["vol_corta_prev"] < ind["vol_precedente_prev"]

    entradas = (expansion_agotada & cierre_tercio_alto & vol_decayendo).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    tr_norm_actual = ind["tr_norm"]

    idx_entradas = np.flatnonzero(entradas.to_numpy())
    for pos in idx_entradas:
        limite = min(pos + hold_bars, n - 1)
        salida_fijada = False
        for j in range(pos + 1, limite + 1):
            val = tr_norm_actual.iloc[j]
            if pd.notna(val) and val < umbral_decaimiento:
                salidas.iloc[j] = True
                salida_fijada = True
                break
        if not salida_fijada:
            salidas.iloc[limite] = True

    return entradas, salidas