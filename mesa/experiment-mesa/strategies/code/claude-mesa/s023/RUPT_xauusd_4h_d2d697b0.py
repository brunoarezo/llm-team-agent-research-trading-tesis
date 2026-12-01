import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (18, 30, "int"),
    "j": (0, 3, "int"),
    "hold": (5, 8, "int"),
}


def indicators(df, m, j, hold):
    half = m // 2

    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    # L: maximo de high en el tramo viejo O = [t-m, t-half-1]
    # tramo viejo visto desde la barra actual: excluye las ultimas `half` barras
    # rolling sobre una ventana de m barras, tomando solo la parte vieja.
    roll_high_m = high.rolling(window=m, min_periods=m).max()
    roll_high_half = high.rolling(window=half, min_periods=half).max()
    # L en t = max(high) de las barras t-m .. t-half-1, calculado via shift
    L = roll_high_m.shift(half) if half > 0 else pd.Series(np.nan, index=df.index)
    # roll_high_m.shift(half) da el max de ventana de m barras terminando en t-half,
    # es decir barras [t-half-m+1, t-half] -> no es exactamente O.
    # Construimos L directamente: max de high en [t-m, t-half-1] relativo a la barra actual.
    L = high.shift(half).rolling(window=m - half, min_periods=m - half).max()

    band_asalto = L * 0.9975
    band_fallo = L * 0.998

    # Asaltos en R: barras del tramo reciente (las ultimas `half` barras antes de t)
    asalto_barra = (high >= band_asalto) & (close < L)
    # suma de asaltos en las ultimas `half` barras (sin incluir la actual)
    asaltos_R = asalto_barra.shift(1).rolling(window=half, min_periods=half).sum()

    # ningun cierre de R supera L: close < L en todas las barras del tramo reciente
    cierre_supera = (close.shift(1) > L)
    algun_cierre_supera_R = cierre_supera.rolling(window=half, min_periods=half).max()
    muro_aguanto = algun_cierre_supera_R == 0

    out = pd.DataFrame(index=df.index)
    out["L"] = L
    out["asaltos_R"] = asaltos_R
    out["muro_aguanto"] = muro_aguanto.astype(float)
    out["band_fallo"] = band_fallo
    out["close"] = close
    out["open"] = open_
    return out


def generate_signals(df, m, j, hold):
    ind = indicators(df, m, j, hold)

    L = ind["L"]
    asaltos_R = ind["asaltos_R"]
    muro_aguanto = ind["muro_aguanto"] == 1.0
    band_fallo = ind["band_fallo"]

    close = df["close"]
    open_ = df["open"]

    hora = df.index.hour
    hora_operable = pd.Series(hora != 0, index=df.index)

    cond_muro = muro_aguanto
    cond_asaltos = asaltos_R >= j
    cond_cierre = (close > L) & (close > open_)
    cond_hora = hora_operable

    entries = cond_muro & cond_asaltos & cond_cierre & cond_hora
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_L = np.nan
    entry_fallo = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    fallo_arr = band_fallo.to_numpy()
    hora_arr = hora.to_numpy()

    exit_signal = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_fallo = fallo_arr[i]
            continue

        bars_since_entry = i - entry_idx
        should_exit = False

        # rama (b): close cae por debajo de L*0.998 (usar el nivel de fallo fijado en la entrada)
        if not np.isnan(entry_fallo) and close_arr[i] < entry_fallo:
            should_exit = True

        # rama (a): cierre de la barra t+hold
        if bars_since_entry >= hold:
            should_exit = True

        # rama (c): tope duro de 14 barras
        if bars_since_entry >= 14:
            should_exit = True

        if should_exit:
            # si la barra de salida es 00:00, postergar al cierre de la de 04:00
            if hora_arr[i] == 0:
                continue
            exit_signal[i] = True
            in_position = False
            entry_idx = -1
            entry_fallo = np.nan

    exits = pd.Series(exit_signal, index=df.index)

    return entries, exits