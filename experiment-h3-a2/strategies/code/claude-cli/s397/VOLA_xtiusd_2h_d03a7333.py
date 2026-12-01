import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (10, 40, "int"),
    "mult_expansion": (1.1, 3.0, "float"),
    "pct_recuperacion": (0.3, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana_atr, mult_expansion, pct_recuperacion, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rango_tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = rango_tr.rolling(ventana_atr, min_periods=ventana_atr).mean()

    rango_barra = high - low
    minimo_ventana = low.rolling(ventana_atr, min_periods=ventana_atr).min()
    es_minimo_extremo = (low <= minimo_ventana).astype(float)

    rango_safe = rango_barra.where(rango_barra > 0, np.nan)
    recuperacion = (close - low) / rango_safe

    expansion_ratio = rango_barra / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_barra"] = rango_barra
    out["expansion_ratio"] = expansion_ratio
    out["es_minimo_extremo"] = es_minimo_extremo
    out["recuperacion"] = recuperacion
    return out


def generate_signals(df, ventana_atr, mult_expansion, pct_recuperacion, hold_max):
    ind = indicators(df, ventana_atr, mult_expansion, pct_recuperacion, hold_max)

    condicion = (
        (ind["expansion_ratio"] > mult_expansion)
        & (ind["es_minimo_extremo"] > 0.5)
        & (ind["recuperacion"] > pct_recuperacion)
    )
    condicion = condicion.fillna(False).astype(bool)

    # La confirmación se formó en la barra ya cerrada; se entra en la barra siguiente.
    senal_entrada = condicion.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    senal_vals = senal_entrada.to_numpy()

    en_posicion = False
    max_barra_entrada = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if close_vals[i] > max_barra_entrada or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                max_barra_entrada = np.nan
                barras_en_posicion = 0

        if not en_posicion and senal_vals[i]:
            entries[i] = True
            en_posicion = True
            max_barra_entrada = high_vals[i]
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits