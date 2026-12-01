import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_window": (2, 8, "int"),
    "umbral_atr": (0.5, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (20, 150, "int"),
}


def indicators(df, ret_window, umbral_atr, hold_bars, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    ret_acum = close / close.shift(ret_window) - 1.0
    umbral_ret = (umbral_atr * atr) / close.shift(ret_window)

    # Hora UTC de cada barra: True si la barra cierra en liquidación de funding.
    hora_cierre = df.index.hour
    es_hora_liquidacion = pd.Series(
        np.isin(hora_cierre, [0, 8, 16]), index=df.index
    )

    max_prev = high.shift(1).rolling(ret_window, min_periods=ret_window).max()

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_acum": ret_acum,
            "umbral_ret": -umbral_ret,
            "es_hora_liquidacion": es_hora_liquidacion,
            "max_prev_ret_window": max_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_window, umbral_atr, hold_bars, atr_len):
    ind = indicators(df, ret_window, umbral_atr, hold_bars, atr_len)
    close = df["close"]

    condicion_bajista = ind["ret_acum"] <= ind["umbral_ret"]
    entries = (ind["es_hora_liquidacion"] & condicion_bajista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    max_prev_vals = ind["max_prev_ret_window"].to_numpy()

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_idx = limite_tiempo
        for j in range(i + 1, limite_tiempo + 1):
            nivel = max_prev_vals[i]
            if not np.isnan(nivel) and close_vals[j] > nivel:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits