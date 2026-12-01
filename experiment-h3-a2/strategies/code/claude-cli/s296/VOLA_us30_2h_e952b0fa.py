import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "pct_cierre": (0.5, 0.9, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, rango_n, k_rango, pct_cierre, hold_bars):
    rango_barra = df["high"] - df["low"]
    rango_medio = rango_barra.rolling(rango_n).mean()

    denom = rango_barra.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / denom

    bajista = (df["close"] < df["open"]).astype(float)
    ratio_rango = rango_barra / rango_medio

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["rango_medio"] = rango_medio
    out["ratio_rango"] = ratio_rango
    out["pos_cierre"] = pos_cierre
    out["bajista"] = bajista
    return out


def generate_signals(df, rango_n, k_rango, pct_cierre, hold_bars):
    ind = indicators(df, rango_n, k_rango, pct_cierre, hold_bars)

    condicion_senal = (
        (ind["ratio_rango"] > k_rango)
        & (ind["bajista"] == 1.0)
        & (ind["pos_cierre"] >= pct_cierre)
    )

    señal = condicion_senal.shift(1).fillna(False).astype(bool)
    max_barra_senal = df["high"].shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    nivel_salida = np.nan

    idx = df.index
    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir_por_tiempo = barras_en_posicion >= hold_bars
            salir_por_precio = (
                not np.isnan(nivel_salida) and df["close"].iloc[i] > nivel_salida
            )
            if salir_por_tiempo or salir_por_precio:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_salida = np.nan
            continue

        if señal.iloc[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0
            nivel_salida = max_barra_senal.iloc[i]

    return entries, exits