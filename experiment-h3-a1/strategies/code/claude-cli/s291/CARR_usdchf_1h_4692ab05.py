import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_periodo": (50, 300, "int"),
    "rsi_periodo": (5, 30, "int"),
    "rsi_entrada": (25.0, 45.0, "float"),
    "rsi_salida": (50.0, 65.0, "float"),
    "max_barras": (5, 60, "int"),
}


def _rsi(close, periodo):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    avg_gan = ganancia.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    avg_per = perdida.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    rs = avg_gan / avg_per.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_per != 0.0, 100.0)
    return rsi


def indicators(df, sma_periodo, rsi_periodo, rsi_entrada, rsi_salida, max_barras):
    close = df["close"]

    sma = close.rolling(window=sma_periodo, min_periods=sma_periodo).mean()
    rsi = _rsi(close, rsi_periodo)
    sobre_sma = close > sma
    giro_alcista = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rsi"] = rsi
    out["sobre_sma"] = sobre_sma
    out["giro_alcista"] = giro_alcista
    out["rsi_entrada_umbral"] = rsi_entrada
    out["rsi_salida_umbral"] = rsi_salida
    out["max_barras"] = max_barras
    return out


def generate_signals(df, sma_periodo, rsi_periodo, rsi_entrada, rsi_salida, max_barras):
    ind = indicators(df, sma_periodo, rsi_periodo, rsi_entrada, rsi_salida, max_barras)

    close = df["close"]
    sma = ind["sma"]
    rsi = ind["rsi"]

    tendencia_ok = close > sma
    retroceso = rsi < rsi_entrada
    giro = close > close.shift(1)

    entries = (tendencia_ok & retroceso & giro).fillna(False)

    salida_rsi = rsi > rsi_salida
    salida_tendencia = close < sma
    exits_base = (salida_rsi | salida_tendencia).fillna(False)

    # Conteo de barras en posición para la salida por tiempo (H barras),
    # calculado de forma causal, barra a barra, sin usar información futura.
    n = len(df)
    entries_arr = entries.to_numpy()
    exits_base_arr = exits_base.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir_tiempo = barras_en_posicion >= max_barras
            if exits_base_arr[i] or salir_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits