import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (30, 150, "int"),
    "n_corto": (3, 15, "int"),
    "n_largo": (15, 60, "int"),
    "frac_contraccion": (0.4, 0.9, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_tendencia, n_corto, n_largo, frac_contraccion, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    rango = (high - low)
    rango_corto = rango.rolling(n_corto, min_periods=n_corto).mean()
    rango_largo = rango.rolling(n_largo, min_periods=n_largo).mean()

    ratio_rango = rango_corto / rango_largo
    umbral_contraccion = frac_contraccion

    tendencia_alcista = close > sma_tendencia
    contraccion = ratio_rango < umbral_contraccion

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["rango_corto"] = rango_corto
    out["rango_largo"] = rango_largo
    out["ratio_rango"] = ratio_rango
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["contraccion"] = contraccion.astype(float)

    return out


def generate_signals(df, n_tendencia, n_corto, n_largo, frac_contraccion, hold_bars):
    ind = indicators(df, n_tendencia, n_corto, n_largo, frac_contraccion, hold_bars)

    close = df["close"]
    sma_tendencia = ind["sma_tendencia"]

    tendencia_alcista = close > sma_tendencia
    contraccion = ind["ratio_rango"] < frac_contraccion

    señal_valida = tendencia_alcista & contraccion & sma_tendencia.notna() & ind["ratio_rango"].notna()

    entradas = señal_valida.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entradas.to_numpy())
    tendencia_np = tendencia_alcista.to_numpy()

    for i in idx_entradas:
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_asignada = False
        # Salida anticipada: cierre por debajo de la media de tendencia
        for j in range(i + 1, limite_tiempo + 1):
            if not tendencia_np[j]:
                salidas.iloc[j] = True
                salida_asignada = True
                break
        if not salida_asignada and limite_tiempo < n:
            salidas.iloc[limite_tiempo] = True

    return entradas, salidas