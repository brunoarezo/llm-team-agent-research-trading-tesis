import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (3, 20, "int"),
    "M": (30, 200, "int"),
    "Z_ENTRADA": (1.0, 3.0, "float"),
    "S_STOP": (1.0, 4.0, "float"),
    "MAX_BARRAS": (5, 100, "int"),
}


def indicators(df, N, M, Z_ENTRADA, S_STOP, MAX_BARRAS):
    close = df["close"]

    # Retorno logarítmico de 1 barra y retorno acumulado de N barras (causal)
    log_ret = np.log(close / close.shift(1))
    ret_cum_N = log_ret.rolling(N).sum()

    # Distribución del retorno acumulado de N barras sobre la ventana M
    ret_mean_M = ret_cum_N.rolling(M).mean()
    ret_std_M = ret_cum_N.rolling(M).std()

    # z-score del retorno acumulado respecto a su propia distribución de M barras
    zscore = (ret_cum_N - ret_mean_M) / ret_std_M

    # Percentil empírico del retorno acumulado sobre la ventana M, en el nivel
    # que corresponde a Z_ENTRADA bajo normalidad (deriva de Z_ENTRADA, no es
    # un parámetro adicional)
    q_level = 0.5 * (1.0 + math.erf(-Z_ENTRADA / math.sqrt(2.0)))
    q_thresh = ret_cum_N.rolling(M).quantile(q_level)

    # Media móvil de contexto (dólar no bajista de fondo)
    ma_M = close.rolling(M).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["ret_cum_N"] = ret_cum_N
    out["ret_mean_M"] = ret_mean_M
    out["ret_std_M"] = ret_std_M
    out["zscore"] = zscore
    out["q_thresh"] = q_thresh
    out["ma_M"] = ma_M
    return out


def generate_signals(df, N, M, Z_ENTRADA, S_STOP, MAX_BARRAS):
    close = df["close"]
    ind = indicators(df, N, M, Z_ENTRADA, S_STOP, MAX_BARRAS)

    zscore = ind["zscore"]
    ret_cum_N = ind["ret_cum_N"]
    q_thresh = ind["q_thresh"]
    ma_M = ind["ma_M"]
    ret_std_M = ind["ret_std_M"]

    # Entrada larga: sobreextensión bajista del par (z-score y percentil
    # extremos) dentro de un contexto de dólar no bajista de fondo
    entries = (
        (zscore < -Z_ENTRADA)
        & (ret_cum_N < q_thresh)
        & (close > ma_M)
    )
    entries = entries.fillna(False)

    # --- Construcción causal de "barras desde la última entrada" y del
    # precio de esa entrada, usando solo información pasada (ffill) ---
    bar_pos = pd.Series(np.arange(len(df)), index=df.index, dtype="float64")

    entry_bar_pos = bar_pos.where(entries)
    entry_bar_pos = entry_bar_pos.ffill()
    bars_since_entry = bar_pos - entry_bar_pos
    bars_since_entry = bars_since_entry.fillna(np.inf)

    entry_price = close.where(entries)
    entry_price = entry_price.ffill()
    ret_since_entry = close / entry_price - 1.0

    # Salida por reversión completa (z-score vuelve a la media o por encima)
    exit_reversion = zscore >= 0.0

    # Salida por stop: el retorno desde la entrada cae más de S_STOP sigmas
    exit_stop = ret_since_entry < (-S_STOP * ret_std_M)

    # Salida por tiempo máximo en la operación
    exit_time = bars_since_entry >= MAX_BARRAS

    exits = exit_reversion | exit_stop | exit_time
    exits = exits.fillna(False)

    return entries, exits