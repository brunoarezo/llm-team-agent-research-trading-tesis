import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (2, 8, "int"),
    "pct_threshold": (5.0, 20.0, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "ma_exit": (10, 30, "int"),
    "max_bars": (6, 18, "int"),
}


def indicators(df, K, pct_threshold, vol_mult, ma_exit, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas K barras (usa solo pasado, sin shift negativo)
    ret_k = close.pct_change(K)

    # Umbral causal: percentil pct_threshold de ret_k dentro de una ventana movil de 500 barras
    quantile = pct_threshold / 100.0
    roll_window = 500
    min_p = max(50, K + 1)
    rolling_thresh = ret_k.rolling(roll_window, min_periods=min_p).quantile(quantile)

    # Posicion del cierre dentro del rango high-low de la barra actual (venta forzada = tercio inferior)
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Ejecucion agresiva: volumen de la barra vs media movil de las ultimas 40 barras
    vol_ma = volume.rolling(40, min_periods=10).mean()
    vol_ratio = volume / vol_ma

    # Media movil de referencia para la salida por recuperacion de precio
    exit_ma = close.rolling(ma_exit, min_periods=max(2, ma_exit // 2)).mean()

    # Flag de sesion asiatica de contado (00:00-06:00 UTC), a partir del index de cada barra
    hour = pd.Series(df.index.hour, index=df.index)
    in_session = ((hour >= 0) & (hour < 6)).astype(float)

    out = pd.DataFrame(
        {
            "ret_k": ret_k,
            "rolling_thresh": rolling_thresh,
            "close_pos_in_range": close_pos_in_range,
            "vol_ratio": vol_ratio,
            "exit_ma": exit_ma,
            "in_session": in_session,
        },
        index=df.index,
    )
    return out


def generate_signals(df, K, pct_threshold, vol_mult, ma_exit, max_bars):
    ind = indicators(df, K, pct_threshold, vol_mult, ma_exit, max_bars)
    close = df["close"]

    in_session = ind["in_session"] > 0.5

    cond_extreme_drop = ind["ret_k"] < ind["rolling_thresh"]
    cond_forced_sell = ind["close_pos_in_range"] < (1.0 / 3.0)
    cond_agg_volume = ind["vol_ratio"] > vol_mult

    entries = in_session & cond_extreme_drop & cond_forced_sell & cond_agg_volume
    entries = entries.fillna(False).astype(bool)

    # Salida 1: el precio recupera la media movil de referencia
    exit_recovery = (close >= ind["exit_ma"]).fillna(False)

    # Salida 2: cierre de la sesion asiatica (nunca se mantiene posicion fuera de sesion)
    exit_session_end = ~in_session

    # Salida 3: maximo de barras en posicion, contadas de forma causal desde la ultima entrada
    pos_index = np.arange(len(df))
    entry_pos_arr = np.where(entries.values, pos_index, np.nan)
    entry_pos = pd.Series(entry_pos_arr, index=df.index).ffill()
    bars_since_entry = pos_index - entry_pos.values
    with np.errstate(invalid="ignore"):
        exit_max_hold_arr = bars_since_entry >= max_bars
    exit_max_hold = pd.Series(exit_max_hold_arr, index=df.index) & entry_pos.notna()

    exits = (exit_recovery | exit_session_end | exit_max_hold).fillna(False).astype(bool)

    return entries, exits