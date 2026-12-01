import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (50, 300, "int"),
    "n_vol": (10, 60, "int"),
    "n_med": (50, 300, "int"),
    "n_pull": (3, 15, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_largo, n_vol, n_med, n_pull, hold_bars):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()

    ret = close.pct_change()
    vol_real = ret.rolling(n_vol).std()
    vol_mediana = vol_real.rolling(n_med).median()

    min_pull = close.rolling(n_pull).min()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["min_pull"] = min_pull
    out["tendencia_alcista"] = close > sma_largo
    out["regimen_contenido"] = vol_real < vol_mediana
    out["es_minimo_retroceso"] = close <= min_pull

    return out


def generate_signals(df, n_largo, n_vol, n_med, n_pull, hold_bars):
    ind = indicators(df, n_largo, n_vol, n_med, n_pull, hold_bars)

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["regimen_contenido"]
        & ind["es_minimo_retroceso"]
    )

    # Todas las condiciones se evalúan sobre barras cerradas y se desplazan
    # una barra antes de combinarse con la barra actual.
    entradas = condicion_entrada.shift(1).fillna(False).astype(bool)

    # Salida incondicional hold_bars barras después de la entrada.
    idx_pos = np.arange(len(df))
    entrada_idx = idx_pos[entradas.values]
    salida_idx = entrada_idx + hold_bars

    salidas = np.zeros(len(df), dtype=bool)
    salida_idx_validos = salida_idx[salida_idx < len(df)]
    salidas[salida_idx_validos] = True

    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas