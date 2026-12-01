import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_momentum": (10, 48, "int"),
    "umbral_momentum": (0.5, 3.0, "float"),
    "atr_periodo": (10, 30, "int"),
    "sma_tendencia": (50, 200, "int"),
    "hora_inicio": (5, 9, "int"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_momentum, umbral_momentum, atr_periodo, sma_tendencia, hora_inicio):
    atr = _atr(df, atr_periodo)
    momentum_norm = (df["close"] - df["close"].shift(n_momentum)) / atr
    sma = df["close"].rolling(sma_tendencia, min_periods=sma_tendencia).mean()

    duracion_horas = 12
    hora = df.index.hour
    hora_fin = (hora_inicio + duracion_horas) % 24
    if hora_inicio < hora_fin:
        en_ventana = (hora >= hora_inicio) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_inicio) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    minimo_12 = df["low"].rolling(12, min_periods=12).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["momentum_norm"] = momentum_norm
    out["sma_tendencia"] = sma
    out["en_ventana_londres_ny"] = en_ventana.astype(float)
    out["minimo_12_barras"] = minimo_12
    return out


def generate_signals(df, n_momentum, umbral_momentum, atr_periodo, sma_tendencia, hora_inicio):
    ind = indicators(df, n_momentum, umbral_momentum, atr_periodo, sma_tendencia, hora_inicio)

    momentum_norm = ind["momentum_norm"]
    sma = ind["sma_tendencia"]
    en_ventana = ind["en_ventana_londres_ny"] > 0.5
    minimo_12 = ind["minimo_12_barras"]

    condicion_entrada = (
        (momentum_norm > umbral_momentum)
        & en_ventana
        & (df["close"] > sma)
    )
    condicion_entrada = condicion_entrada.fillna(False)

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    close = df["close"].values
    cond_entrada_arr = condicion_entrada.values
    momentum_arr = momentum_norm.values
    minimo_arr = minimo_12.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            momentum_valido = not np.isnan(momentum_arr[i])
            minimo_valido = not np.isnan(minimo_arr[i])

            salir = False
            if minimo_valido and close[i] < minimo_arr[i]:
                salir = True
            elif momentum_valido and momentum_arr[i] < 0.0:
                salir = True
            elif barras_en_posicion >= 36:
                salir = True

            if salir:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada_arr[i]:
                entradas[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits