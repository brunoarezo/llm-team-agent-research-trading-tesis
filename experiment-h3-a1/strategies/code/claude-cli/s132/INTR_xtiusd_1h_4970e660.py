import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 14, "int"),
    "hold_bars": (1, 5, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (0.5, 3.5, "float"),
}


def indicators(df, hora_entrada, hold_bars, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dia = df.index.normalize()
    apertura_dia = close.groupby(dia).transform("first")
    ret_desde_apertura = (close - apertura_dia) / apertura_dia

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_entrada = hora == hora_entrada

    out = pd.DataFrame(
        {
            "ret_desde_apertura": ret_desde_apertura,
            "atr": atr,
            "es_hora_entrada": es_hora_entrada.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, hora_entrada, hold_bars, atr_n, stop_atr)
    ret_desde_apertura = ind["ret_desde_apertura"]
    atr = ind["atr"]

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_entrada = hora == hora_entrada

    condicion_flujo = ret_desde_apertura < 0.0

    entries = (es_hora_entrada & condicion_flujo & atr.notna()).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy(dtype=float)
    high_vals = high.to_numpy(dtype=float)
    low_vals = low.to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)

    for i in entry_idx:
        precio_entrada = close_vals[i]
        atr_entrada = atr_vals[i]
        limite_temporal = min(i + hold_bars, n - 1)

        salida_idx = limite_temporal
        for j in range(i + 1, limite_temporal + 1):
            perdida = precio_entrada - low_vals[j]
            if not np.isnan(atr_entrada) and perdida >= stop_atr * atr_entrada:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits