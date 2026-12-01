import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (3, 12, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "vol_window": (20, 100, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "ma_exit": (5, 40, "int"),
}


def indicators(df, n_barras, k_sigma, vol_window, vol_mult, ma_exit):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Retorno logarítmico acumulado de las últimas n_barras barras (solo pasado)
    ret_n = np.log(close / close.shift(n_barras))

    # Desviación típica del retorno de 1 barra sobre vol_window barras,
    # escalada a la ventana de n_barras (raíz del tiempo), sin mirar el futuro
    r1 = np.log(close / close.shift(1))
    std_1 = r1.rolling(vol_window, min_periods=max(5, vol_window // 3)).std()
    std_n = std_1 * math.sqrt(n_barras)

    # Umbral de caída: negativo, k_sigma veces la std escalada
    drop_threshold = -k_sigma * std_n

    # Volumen (proxy de tics) acumulado en las últimas n_barras barras
    vol_sum = volume.rolling(n_barras).sum()
    # Mediana móvil de ese acumulado sobre las 500 barras previas (histórico, no futuro)
    vol_median = vol_sum.rolling(500, min_periods=50).median()
    vol_ratio = vol_sum / vol_median

    # Mínimo de las n_barras previas a la barra actual (excluye la barra actual)
    prev_low_min = low.shift(1).rolling(n_barras).min()

    # Media móvil de salida
    sma_exit = close.rolling(ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_n"] = std_n
    out["drop_threshold"] = drop_threshold
    out["vol_sum"] = vol_sum
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["prev_low_min"] = prev_low_min
    out["sma_exit"] = sma_exit
    out["close"] = close
    return out


def generate_signals(df, n_barras, k_sigma, vol_window, vol_mult, ma_exit):
    ind = indicators(df, n_barras, k_sigma, vol_window, vol_mult, ma_exit)

    cond_caida = ind["ret_n"] < ind["drop_threshold"]
    cond_volumen = ind["vol_ratio"] > vol_mult
    cond_venta_activa = ind["close"] < ind["prev_low_min"]

    entries_raw = (cond_caida & cond_volumen & cond_venta_activa).fillna(False)

    close = df["close"].values
    sma = ind["sma_exit"].values
    entries_arr = entries_raw.values
    n = len(df)

    # Horizonte máximo de permanencia: múltiplo del propio parámetro de salida,
    # así ma_exit sigue determinando también cuándo se fuerza el cierre.
    hold_max = max(4, ma_exit * 4)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            sma_i = sma[i]
            reversion_ok = (not np.isnan(sma_i)) and (close[i] > sma_i)
            if reversion_ok or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0
                continue  # no reabrir en la misma barra de salida

        if (not in_position) and entries_arr[i]:
            entries_out[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits