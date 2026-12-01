import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_ma": (10, 60, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df, n_atr, n_ma, k_entrada, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    dist_atr = (ma - close) / atr

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(
        {
            "atr": atr,
            "ma": ma,
            "dist_atr": dist_atr,
            "pos_en_rango": pos_en_rango,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, n_ma, k_entrada, max_barras):
    ind = indicators(df, n_atr, n_ma, k_entrada, max_barras)

    close = df["close"]
    ma = ind["ma"]

    cond_sobreextension = ind["dist_atr"] > k_entrada
    cond_tercio_inferior = ind["pos_en_rango"] < 0.33

    entradas = (cond_sobreextension & cond_tercio_inferior).fillna(False)

    cond_retorno_ma = close > ma
    cond_retorno_ma = cond_retorno_ma.fillna(False)

    entradas_idx = np.where(entradas.to_numpy())[0]
    n = len(df)
    salidas = np.zeros(n, dtype=bool)
    retorno_ma_arr = cond_retorno_ma.to_numpy()

    ultima_salida = -1
    for i in entradas_idx:
        if i <= ultima_salida:
            continue
        limite = min(i + max_barras, n - 1)
        j = i + 1
        salida_idx = limite
        while j <= limite:
            if retorno_ma_arr[j]:
                salida_idx = j
                break
            j += 1
        salidas[salida_idx] = True
        ultima_salida = salida_idx

    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas