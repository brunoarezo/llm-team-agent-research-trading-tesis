import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (5, 11, "int"),
    "hora_salida": (17, 23, "int"),
    "sma_n": (5, 30, "int"),
    "k_vol": (1.0, 3.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, sma_n, k_vol):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) de cada barra, usando solo su propio OHLC
    # y el cierre de la barra anterior (ninguna barra futura interviene).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR y SMA sobre sma_n barras, conocidos al cierre de cada barra.
    atr = tr.rolling(sma_n, min_periods=sma_n).mean()
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    # Versión rezagada para la condición de volumen/volatilidad de la barra
    # ANTERIOR a la de entrada (estrictamente pasada, sin usar la barra actual).
    tr_prev = tr.shift(1)
    atr_prev = atr.shift(1)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "tr_prev": tr_prev,
            "atr_prev": atr_prev,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, sma_n, k_vol):
    ind = indicators(df, hora_entrada, hora_salida, sma_n, k_vol)

    hour = ind["hour"].to_numpy()
    sma = ind["sma"].to_numpy()
    atr = ind["atr"].to_numpy()
    tr_prev = ind["tr_prev"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    close_v = df["close"].to_numpy()
    low_v = df["low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(n):
        if in_position:
            # Stop de protección: mínimo de la barra de entrada menos k_vol*ATR,
            # calculado y fijado en el momento de la entrada (ya conocido).
            if low_v[i] < stop_level:
                exits[i] = True
                in_position = False
                stop_level = np.nan
                continue
            # Salida programada al cierre de la barra de fin de sesión americana.
            if hour[i] == hora_salida:
                exits[i] = True
                in_position = False
                stop_level = np.nan
                continue
        else:
            if hour[i] == hora_entrada:
                cond_trend = (
                    not np.isnan(sma[i]) and close_v[i] > sma[i]
                )
                cond_vol = (
                    not np.isnan(tr_prev[i])
                    and not np.isnan(atr_prev[i])
                    and tr_prev[i] <= k_vol * atr_prev[i]
                )
                if cond_trend and cond_vol and not np.isnan(atr[i]):
                    entries[i] = True
                    in_position = True
                    stop_level = low_v[i] - k_vol * atr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits