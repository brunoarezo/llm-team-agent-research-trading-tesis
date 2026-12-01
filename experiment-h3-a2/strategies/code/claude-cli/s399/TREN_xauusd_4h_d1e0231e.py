import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_largo": (20, 60, "int"),
    "pct_vol": (0.3, 0.6, "float"),
    "canal_salida": (10, 20, "int"),
    "stop_atr": (2.0, 4.0, "float"),
}


def indicators(df, canal_largo, pct_vol, canal_salida, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = close.shift(1).rolling(canal_largo).max()
    canal_min_salida = close.shift(1).rolling(canal_salida).min()

    log_ret = np.log(close / close.shift(1))
    vol_realizada = log_ret.rolling(20).std()

    vol_percentil = vol_realizada.rolling(250).rank(pct=True)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["vol_realizada"] = vol_realizada
    out["vol_percentil"] = vol_percentil
    out["atr"] = atr
    return out


def generate_signals(df, canal_largo, pct_vol, canal_salida, stop_atr):
    close = df["close"]
    ind = indicators(df, canal_largo, pct_vol, canal_salida, stop_atr)

    canal_max = ind["canal_max"]
    canal_min_salida = ind["canal_min_salida"]
    vol_percentil = ind["vol_percentil"]
    atr = ind["atr"]

    ruptura = close > canal_max
    vol_baja = vol_percentil <= pct_vol
    entries = (ruptura & vol_baja).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = -np.inf

    close_vals = close.values
    canal_min_vals = canal_min_salida.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if en_posicion:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            salida_canal = (
                not np.isnan(canal_min_vals[i]) and close_vals[i] < canal_min_vals[i]
            )
            salida_trailing = (
                not np.isnan(atr_vals[i])
                and close_vals[i] < (max_desde_entrada - stop_atr * atr_vals[i])
            )

            if salida_canal or salida_trailing:
                exits.iloc[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf
        else:
            if entries_vals[i]:
                en_posicion = True
                max_desde_entrada = close_vals[i]

    return entries, exits