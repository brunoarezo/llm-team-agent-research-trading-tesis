import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_canal": (30, 200, "int"),
    "retroceso_min": (0.05, 0.25, "float"),
    "retroceso_max": (0.3, 0.6, "float"),
    "hold_bars": (6, 60, "int"),
}


def indicators(df, ventana_canal, retroceso_min, retroceso_max, hold_bars):
    close = df["close"]

    canal_max = close.rolling(ventana_canal).max()
    canal_min = close.rolling(ventana_canal).min()
    canal_rango = (canal_max - canal_min).replace(0, np.nan)

    percentil_close = (close - canal_min) / canal_rango

    retroceso_frac = (canal_max - close) / canal_rango

    log_ret = np.log(close / close.shift(1))
    vol_realizada = log_ret.rolling(12).std()
    vol_media = vol_realizada.rolling(ventana_canal).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["canal_rango"] = canal_rango
    out["percentil_close"] = percentil_close
    out["retroceso_frac"] = retroceso_frac
    out["vol_realizada"] = vol_realizada
    out["vol_media"] = vol_media
    return out


def generate_signals(df, ventana_canal, retroceso_min, retroceso_max, hold_bars):
    ind = indicators(df, ventana_canal, retroceso_min, retroceso_max, hold_bars)
    close = df["close"]

    tendencia_vigente = ind["percentil_close"] > 0.60
    retroceso_acotado = (ind["retroceso_frac"] >= retroceso_min) & (
        ind["retroceso_frac"] <= retroceso_max
    )
    desapalancamiento_terminado = ind["vol_realizada"] < ind["vol_media"]

    entries = (
        tendencia_vigente
        & retroceso_acotado
        & desapalancamiento_terminado
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    canal_max_previo_arr = ind["canal_max"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    activo = False
    barras_transcurridas = 0
    canal_max_en_entrada = np.nan

    for i in range(n):
        if activo:
            barras_transcurridas += 1
            recupero_canal = (
                not np.isnan(canal_max_en_entrada)
                and close_arr[i] >= canal_max_en_entrada
            )
            if barras_transcurridas >= hold_bars or recupero_canal:
                exits.iloc[i] = True
                activo = False
                barras_transcurridas = 0
                canal_max_en_entrada = np.nan

        if entries_arr[i] and not activo:
            activo = True
            barras_transcurridas = 0
            canal_max_en_entrada = canal_max_previo_arr[i]

    return entries, exits