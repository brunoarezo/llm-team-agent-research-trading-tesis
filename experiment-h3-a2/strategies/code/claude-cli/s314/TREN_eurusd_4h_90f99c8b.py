import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 100, "int"),
    "n_corta": (5, 25, "int"),
    "ratio_vol": (0.4, 1.1, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_tendencia, n_corta, ratio_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_tendencia = close.rolling(n_tendencia).mean()
    sma_corta = close.rolling(n_corta).mean()

    slope_window = max(int(n_tendencia / 4), 2)
    sma_tendencia_prev = sma_tendencia.shift(slope_window)
    pendiente = sma_tendencia - sma_tendencia_prev

    tendencia_alcista = (close > sma_tendencia) & (pendiente > 0)

    retroceso = (close < sma_corta) & (close > sma_tendencia)

    vol_medio_corta = volume.rolling(n_corta).mean()

    cruce_bajo_corta = close < sma_corta
    grupo_retroceso = (cruce_bajo_corta != cruce_bajo_corta.shift(1)).cumsum()

    vol_medio_retroceso = volume.groupby(grupo_retroceso).transform(
        lambda s: s.expanding().mean()
    )
    vol_medio_retroceso = vol_medio_retroceso.where(cruce_bajo_corta)

    participacion_baja = vol_medio_retroceso < (ratio_vol * vol_medio_corta)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_corta"] = sma_corta
    out["pendiente"] = pendiente
    out["tendencia_alcista"] = tendencia_alcista
    out["retroceso"] = retroceso
    out["vol_medio_corta"] = vol_medio_corta
    out["vol_medio_retroceso"] = vol_medio_retroceso
    out["participacion_baja"] = participacion_baja

    return out


def generate_signals(df, n_tendencia, n_corta, ratio_vol, hold_max):
    ind = indicators(df, n_tendencia, n_corta, ratio_vol, hold_max)

    close = df["close"]
    sma_tendencia = ind["sma_tendencia"]
    sma_corta = ind["sma_corta"]

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["retroceso"]
        & ind["participacion_baja"].fillna(False)
    )

    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    condicion_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    sma_corta_arr = sma_corta.to_numpy()
    sma_tendencia_arr = sma_tendencia.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not en_posicion:
            if condicion_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_objetivo = (
                not np.isnan(close_arr[i])
                and not np.isnan(sma_corta_arr[i])
                and close_arr[i] > sma_corta_arr[i]
            )
            salida_ruptura = (
                not np.isnan(close_arr[i])
                and not np.isnan(sma_tendencia_arr[i])
                and close_arr[i] < sma_tendencia_arr[i]
            )
            salida_tiempo = barras_en_posicion >= hold_max

            if salida_objetivo or salida_ruptura or salida_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits