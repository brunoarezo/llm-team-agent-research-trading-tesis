import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "percentil_comp": (20.0, 60.0, "float"),
    "n_canal": (10, 40, "int"),
    "mult_vol": (1.1, 2.5, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, percentil_comp, n_canal, mult_vol, stop_atr):
    atr = _atr(df, atr_n)

    # Percentil móvil del ATR sobre las últimas 200 barras (sin usar datos futuros)
    atr_pctl_umbral = atr.rolling(200, min_periods=atr_n).apply(
        lambda x: np.nanpercentile(x, percentil_comp), raw=True
    )
    compresion = atr < atr_pctl_umbral

    canal_alto = df["high"].shift(1).rolling(n_canal, min_periods=n_canal).max()
    n_mitad = max(1, n_canal // 2)
    canal_bajo_salida = df["low"].shift(1).rolling(n_mitad, min_periods=n_mitad).min()

    vol_medio = df["volume"].shift(1).rolling(n_canal, min_periods=n_canal).mean()
    vol_ratio = df["volume"] / vol_medio

    stop_nivel = df["close"] - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctl_umbral"] = atr_pctl_umbral
    out["compresion"] = compresion.astype(float)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["vol_ratio"] = vol_ratio
    out["stop_nivel"] = stop_nivel
    return out


def generate_signals(df, atr_n, percentil_comp, n_canal, mult_vol, stop_atr):
    ind = indicators(df, atr_n, percentil_comp, n_canal, mult_vol, stop_atr)

    ruptura = df["close"] > ind["canal_alto"]
    confirmacion_vol = ind["vol_ratio"] > mult_vol

    entries = (ind["compresion"] > 0) & ruptura & confirmacion_vol
    entries = entries.fillna(False)

    n_mitad = max(1, n_canal // 2)
    hold_max = n_canal * 3  # límite de barras en posición, ligado a n_canal

    salida_canal = df["close"] < ind["canal_bajo_salida"]
    salida_canal = salida_canal.fillna(False)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    entrada_precio = np.nan
    stop_nivel_actual = np.nan
    barras_en_pos = 0

    close = df["close"].values
    entries_arr = entries.values
    salida_canal_arr = salida_canal.values
    stop_arr = ind["stop_nivel"].values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_pos += 1
            stop_hit = close[i] < (entrada_precio - stop_atr * (entrada_precio - stop_arr[i] + stop_atr * 0))
            # Evaluar stop fijo definido al momento de entrada usando ATR de la barra de entrada
            stop_hit = close[i] < stop_nivel_actual
            hold_hit = barras_en_pos >= hold_max
            canal_hit = salida_canal_arr[i]
            if stop_hit or hold_hit or canal_hit:
                exits_arr[i] = True
                en_posicion = False
                entrada_precio = np.nan
                stop_nivel_actual = np.nan
                barras_en_pos = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                entrada_precio = close[i]
                stop_nivel_actual = stop_arr[i]
                barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits