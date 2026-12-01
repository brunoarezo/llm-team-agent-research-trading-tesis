import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "mult_rango": (1.2, 3.5, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_banda, k_banda, mult_rango, hold_max):
    close = df["close"]
    tr = _true_range(df)
    atr = tr.rolling(n_banda, min_periods=n_banda).mean()
    media = close.rolling(n_banda, min_periods=n_banda).mean()
    banda_inferior = media - k_banda * atr
    rango_barra = df["high"] - df["low"]
    umbral_rango = mult_rango * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["media"] = media
    out["banda_inferior"] = banda_inferior
    out["rango_barra"] = rango_barra
    out["umbral_rango"] = umbral_rango
    out["close_bajo_banda"] = close < banda_inferior
    out["rango_amplio"] = rango_barra > umbral_rango
    out["cierre_bajista_actual"] = close < close.shift(1)
    out["cierre_bajista_previo"] = close.shift(1) < close.shift(2)
    return out


def generate_signals(df, n_banda, k_banda, mult_rango, hold_max):
    ind = indicators(df, n_banda, k_banda, mult_rango, hold_max)
    close = df["close"]

    condicion_entrada = (
        ind["close_bajo_banda"]
        & ind["rango_amplio"]
        & ind["cierre_bajista_actual"]
        & ind["cierre_bajista_previo"]
    )
    condicion_entrada = condicion_entrada.fillna(False)

    entries = condicion_entrada.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    media = ind["media"].values
    close_vals = close.values
    entries_vals = entries.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_banda = (not np.isnan(media[i])) and (close_vals[i] > media[i])
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_banda or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if not en_posicion and entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits