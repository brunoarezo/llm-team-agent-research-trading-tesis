import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_sma": (30, 150, "int"),
    "mult_rango": (1.5, 5.0, "float"),
    "umbral_vol": (1.2, 4.0, "float"),
    "barras_max": (5, 40, "int"),
    "mult_invalidacion": (0.2, 1.0, "float"),
}


def indicators(df, periodo_sma, mult_rango, umbral_vol, barras_max, mult_invalidacion):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango_rel = (high - low) / close
    sma_rango_rel = rango_rel.rolling(periodo_sma, min_periods=periodo_sma).mean()
    sma_volume = volume.rolling(periodo_sma, min_periods=periodo_sma).mean()
    vol_rel = volume / sma_volume
    umbral_rango_din = mult_rango * sma_rango_rel
    vela_bajista = (close < open_).astype(int)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["sma_rango_rel"] = sma_rango_rel
    out["umbral_rango_din"] = umbral_rango_din
    out["vol_rel"] = vol_rel
    out["sma_volume"] = sma_volume
    out["vela_bajista"] = vela_bajista
    return out


def generate_signals(df, periodo_sma, mult_rango, umbral_vol, barras_max, mult_invalidacion):
    ind = indicators(df, periodo_sma, mult_rango, umbral_vol, barras_max, mult_invalidacion)

    condicion_entrada = (
        (ind["rango_rel"] > ind["umbral_rango_din"])
        & (ind["vol_rel"] > umbral_vol)
        & (df["close"] < df["open"])
        & ind["rango_rel"].notna()
        & ind["vol_rel"].notna()
    )

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    cond_arr = condicion_entrada.values

    en_posicion = False
    entrada_high = 0.0
    entrada_low = 0.0
    entrada_rango = 0.0
    barras_desde_entrada = 0

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries[i] = True
                en_posicion = True
                entrada_high = high[i]
                entrada_low = low[i]
                entrada_rango = entrada_high - entrada_low
                barras_desde_entrada = 0
        else:
            barras_desde_entrada += 1
            recuperacion = close[i] > entrada_high
            invalidacion = close[i] < (entrada_low - mult_invalidacion * entrada_rango)
            timeout = barras_desde_entrada >= barras_max

            if recuperacion or invalidacion or timeout:
                exits[i] = True
                en_posicion = False

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas