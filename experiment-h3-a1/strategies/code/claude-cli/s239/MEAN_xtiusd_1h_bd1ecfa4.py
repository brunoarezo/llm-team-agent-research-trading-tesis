import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (10, 60, "int"),
    "mult_vol": (1.5, 5.0, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "pos_cierre": (0.1, 0.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, w, mult_vol, mult_rango, pos_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_seguro = rango.replace(0, np.nan)

    vol_mediana = volume.rolling(window=w, min_periods=w).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=w, min_periods=w).mean()

    pos_en_rango = (close - low) / rango_seguro

    vol_expandido = volume > (mult_vol * vol_mediana)
    rango_expandido = rango > (mult_rango * atr)
    cierre_bajo = pos_en_rango < pos_cierre

    capitulacion = vol_expandido & rango_expandido & cierre_bajo

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["vol_mediana"] = vol_mediana
    out["atr"] = atr
    out["pos_en_rango"] = pos_en_rango
    out["vol_expandido"] = vol_expandido.astype(float)
    out["rango_expandido"] = rango_expandido.astype(float)
    out["cierre_bajo"] = cierre_bajo.astype(float)
    out["capitulacion"] = capitulacion.astype(float)
    # hold_max no interviene en el cálculo de indicadores continuos,
    # solo en la lógica temporal de salida (generate_signals).
    out["hold_max_param"] = float(hold_max)
    return out


def generate_signals(df, w, mult_vol, mult_rango, pos_cierre, hold_max):
    ind = indicators(df, w, mult_vol, mult_rango, pos_cierre, hold_max)

    capitulacion = ind["capitulacion"].to_numpy(dtype=bool)
    high = df["high"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    umbral_salida = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close[i] > umbral_salida or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                umbral_salida = np.nan

        if (not in_position) and (not exits[i]) and i >= 1:
            if capitulacion[i - 1]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                umbral_salida = high[i - 1]

    entradas = pd.Series(entries, index=df.index, dtype=bool)
    salidas = pd.Series(exits, index=df.index, dtype=bool)
    return entradas, salidas