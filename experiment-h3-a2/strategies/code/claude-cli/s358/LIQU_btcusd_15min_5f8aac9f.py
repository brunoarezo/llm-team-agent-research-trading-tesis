import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_bars": (5, 40, "int"),       # ventana (en barras de 15min) de la caida vertical
    "k_caida": (0.5, 4.0, "float"),     # multiplo de la desviacion de retornos de barra exigido a la caida
    "frac_tics": (0.2, 0.9, "float"),   # fraccion de la media de volumen por debajo de la cual se considera colapsada la actividad
    "hold_bars": (10, 80, "int"),       # horizonte maximo de tenencia en barras
}


def indicators(df, caida_bars, k_caida, frac_tics, hold_bars):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # retorno acumulado de las ultimas caida_bars barras (caida vertical)
    ret_caida = close / close.shift(caida_bars) - 1.0

    # desviacion de los retornos de barra de las ultimas 200 barras (sin usar la barra actual futura)
    ret_bar = close.pct_change()
    std200 = ret_bar.rolling(200, min_periods=200).std()

    # umbral de caida (negativo)
    threshold = -k_caida * std200

    # actividad de tics (proxy: volumen) de la ultima barra vs media de 200 barras
    vol_mean200 = volume.rolling(200, min_periods=200).mean()
    vol_ratio = volume / vol_mean200

    # minimo de low de las caida_bars barras PREVIAS a la actual (no incluye la barra actual)
    low_min_prev = low.shift(1).rolling(caida_bars, min_periods=caida_bars).min()

    out = pd.DataFrame(
        {
            "ret_caida": ret_caida,
            "std200": std200,
            "threshold": threshold,
            "vol_ratio": vol_ratio,
            "low_min_prev": low_min_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, caida_bars, k_caida, frac_tics, hold_bars):
    ind = indicators(df, caida_bars, k_caida, frac_tics, hold_bars)

    cond_caida = ind["ret_caida"] < ind["threshold"]
    cond_tics_colapsados = ind["vol_ratio"] < frac_tics
    cond_no_nuevo_minimo = df["low"] >= ind["low_min_prev"]

    entries = (cond_caida & cond_tics_colapsados & cond_no_nuevo_minimo).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        inicio_caida = pos - caida_bars
        if inicio_caida < 0:
            continue

        # nivel de cierre caida_bars barras antes del inicio de la caida
        nivel_objetivo_pos = inicio_caida - caida_bars
        nivel_objetivo = close[nivel_objetivo_pos] if nivel_objetivo_pos >= 0 else np.nan

        # minimo del tramo de caida (entre el inicio de la caida y la barra de entrada)
        stop_nivel = low[inicio_caida : pos + 1].min()

        fin_ventana = min(pos + hold_bars, n - 1)
        pos_salida = fin_ventana  # por defecto, salida por tiempo

        for j in range(pos + 1, fin_ventana + 1):
            if close[j] < stop_nivel:
                pos_salida = j
                break
            if not np.isnan(nivel_objetivo) and close[j] >= nivel_objetivo:
                pos_salida = j
                break

        exits[pos_salida] = True

    exits = pd.Series(exits, index=df.index)
    return entries, exits