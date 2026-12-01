import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (20, 100, "int"),
    "desv_mult": (1.0, 4.0, "float"),
    "tic_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, desv_mult, tic_mult, hold_bars):
    close = df["close"]

    # Retorno acumulado de las dos últimas barras cerradas (log-retorno de 2 barras)
    ret2 = np.log(close / close.shift(2))

    # Desviación típica del retorno de dos barras medida sobre vol_n barras (histórico, sin la barra actual)
    ret2_std = ret2.shift(1).rolling(window=vol_n, min_periods=vol_n).std()

    # Umbral de desplazamiento (negativo, para detectar caídas bruscas)
    umbral_desplazamiento = -desv_mult * ret2_std

    # Media de volumen de tics de las últimas vol_n barras (histórico, sin la barra actual)
    vol_media = df["volume"].shift(1).rolling(window=vol_n, min_periods=vol_n).mean()
    umbral_volumen = tic_mult * vol_media

    # Cierre de referencia: el cierre de la barra anterior al inicio del desplazamiento
    # El desplazamiento ocurre en las 2 últimas barras (t-1 y t), por lo que el inicio
    # del desplazamiento es la barra t-2, y su barra anterior es t-3.
    close_pre_desplazamiento = close.shift(3)

    out = pd.DataFrame(index=df.index)
    out["ret2"] = ret2
    out["ret2_std"] = ret2_std
    out["umbral_desplazamiento"] = umbral_desplazamiento
    out["volume"] = df["volume"]
    out["vol_media"] = vol_media
    out["umbral_volumen"] = umbral_volumen
    out["close_pre_desplazamiento"] = close_pre_desplazamiento

    return out


def generate_signals(df, vol_n, desv_mult, tic_mult, hold_bars):
    ind = indicators(df, vol_n, desv_mult, tic_mult, hold_bars)
    close = df["close"]

    condicion_desplazamiento = ind["ret2"] < ind["umbral_desplazamiento"]
    condicion_actividad = ind["volume"] > ind["umbral_volumen"]

    valid = ind["ret2_std"].notna() & ind["vol_media"].notna() & ind["close_pre_desplazamiento"].notna()

    entries = condicion_desplazamiento & condicion_actividad & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    close_pre_arr = ind["close_pre_desplazamiento"].to_numpy()

    for i in entry_idx:
        nivel_recuperacion = close_pre_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite  # salida por tiempo, por defecto

        for j in range(i + 1, limite + 1):
            if close_arr[j] >= nivel_recuperacion:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits