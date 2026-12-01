import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),      # ventana para la desviación típica de retornos
    "k": (1.0, 3.0, "float"),      # múltiplo de la desviación típica para el shock de caída
    "ma_n": (10, 60, "int"),       # ventana de la media móvil de referencia
    "hold_max": (3, 20, "int"),    # nº máximo de barras en posición
}


def indicators(df, vol_n, k, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de la barra cerrada.
    ret = close.pct_change()

    # Desviación típica de los retornos de las vol_n barras PREVIAS a la actual
    # (shift(1) para no incluir el retorno de la propia barra de entrada).
    std_prev = ret.rolling(vol_n).std().shift(1)

    # Media móvil de referencia (usa solo cierres hasta la barra actual, inclusive).
    ma = close.rolling(ma_n).mean()

    # Posición del cierre dentro del rango propio de la barra (0 = en el low, 1 = en el high).
    bar_range = (high - low).replace(0.0, np.nan)
    pct_range = (close - low) / bar_range

    # Punto medio de cada barra (se usa como referencia de salida cuando la barra es la de entrada).
    mid = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "ret": ret,
            "std_prev": std_prev,
            "ma": ma,
            "pct_range": pct_range,
            "mid": mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, k, ma_n, hold_max):
    ind = indicators(df, vol_n, k, ma_n, hold_max)

    ret = ind["ret"]
    std_prev = ind["std_prev"]
    ma = ind["ma"]
    pct_range = ind["pct_range"]

    close = df["close"]

    # Condición de entrada: caída de shock (por debajo de -k desviaciones),
    # cierre en el tercio inferior del rango propio, y cierre por debajo de la media móvil.
    entries_raw = (
        (ret < (-k * std_prev))
        & (pct_range <= (1.0 / 3.0))
        & (close < ma)
    )
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.values
    ma_v = ma.values
    high_v = df["high"].values
    low_v = df["low"].values
    entries_raw_v = entries_raw.values

    in_position = False
    entry_mid = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            cur_ma = ma_v[i]
            recovered_ma = (not np.isnan(cur_ma)) and (close_v[i] >= cur_ma)
            recovered_mid = close_v[i] >= entry_mid
            time_stop = bars_held >= hold_max

            if recovered_ma or recovered_mid or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_mid = np.nan
                bars_held = 0
        else:
            if entries_raw_v[i]:
                entries.iloc[i] = True
                in_position = True
                entry_mid = (high_v[i] + low_v[i]) / 2.0
                bars_held = 0

    return entries, exits