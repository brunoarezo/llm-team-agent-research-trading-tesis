import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 40, "int"),
    "n_ancha": (40, 120, "int"),
    "k_comp": (0.4, 0.9, "float"),
    "k_tics": (1.0, 2.5, "float"),
    "stop_atr": (1.5, 4.0, "float"),
}


def indicators(df, n_canal, n_ancha, k_comp, k_tics, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n_canal_i = int(n_canal)
    n_ancha_i = int(n_ancha)

    rango_canal = high.rolling(n_canal_i).max() - low.rolling(n_canal_i).min()
    mediana_ancha = rango_canal.rolling(n_ancha_i).median()
    compresion = rango_canal < (k_comp * mediana_ancha)

    max_prev = high.rolling(n_canal_i).max().shift(1)
    min_prev = low.rolling(n_canal_i).min().shift(1)

    vol_medio = volume.rolling(n_canal_i).mean().shift(1)
    tics_confirma = volume > (k_tics * vol_medio)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_canal_i).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_canal"] = rango_canal
    out["mediana_ancha"] = mediana_ancha
    out["compresion"] = compresion.astype(float)
    out["max_prev"] = max_prev
    out["min_prev"] = min_prev
    out["vol_medio"] = vol_medio
    out["tics_confirma"] = tics_confirma.astype(float)
    out["atr"] = atr
    out["stop_nivel"] = np.nan  # se calcula dinámicamente en generate_signals

    return out


def generate_signals(df, n_canal, n_ancha, k_comp, k_tics, stop_atr):
    n_canal_i = int(n_canal)
    n_ancha_i = int(n_ancha)
    hold_max = 20  # nota: parametro fijo interno, no libre (ver contrato: max 5 params)

    ind = indicators(df, n_canal, n_ancha, k_comp, k_tics, stop_atr)

    close = df["close"]

    ruptura = close > ind["max_prev"]
    entradas_raw = (
        ind["compresion"].astype(bool)
        & ruptura
        & ind["tics_confirma"].astype(bool)
    )
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    stop_nivel = np.nan
    barras_en_posicion = 0

    min_prev_arr = ind["min_prev"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()
    entradas_raw_arr = entradas_raw.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entradas_raw_arr[i]:
                atr_val = atr_arr[i]
                if not np.isnan(atr_val):
                    en_posicion = True
                    precio_entrada = close_arr[i]
                    stop_nivel = precio_entrada - stop_atr * atr_val
                    barras_en_posicion = 0
                    entradas.iloc[i] = True
        else:
            barras_en_posicion += 1
            salida_canal = close_arr[i] < min_prev_arr[i] if not np.isnan(min_prev_arr[i]) else False
            salida_stop = close_arr[i] < stop_nivel if not np.isnan(stop_nivel) else False
            salida_tiempo = barras_en_posicion >= hold_max

            if salida_canal or salida_stop or salida_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_nivel = np.nan
                barras_en_posicion = 0

    return entradas, salidas