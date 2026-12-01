import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_n": (3, 20, "int"),
    "drop_k": (0.5, 4.0, "float"),
    "vol_n": (10, 100, "int"),
    "trend_n": (20, 200, "int"),
    "hold_max": (12, 96, "int"),
}


def indicators(df, drop_n, drop_k, vol_n, trend_n, hold_max):
    close = df["close"]

    # Retorno acumulado de las ultimas drop_n barras (usa solo pasado).
    cum_ret = close / close.shift(drop_n) - 1.0

    # Volatilidad de referencia: desviacion tipica de los retornos de vol_n barras.
    ret_1 = close.pct_change()
    vol = ret_1.rolling(vol_n, min_periods=vol_n).std()

    # Umbral de caida desproporcionada (negativo).
    threshold = -drop_k * vol

    # Filtro estructural de tendencia.
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    # Maximo de las drop_n barras previas, para detectar el "deshacer" del desplome.
    roll_max_drop = close.rolling(drop_n, min_periods=drop_n).max()

    # Ventana de fin de semana / noche del viernes (hora del indice del servidor).
    hour = df.index.hour
    dow = df.index.dayofweek  # 0=lunes ... 4=viernes, 5=sabado, 6=domingo
    is_weekend_window = (
        (dow == 5) | (dow == 6) | ((dow == 4) & (hour >= 21))
    ).astype(float)

    out = pd.DataFrame(
        {
            "cum_ret": cum_ret,
            "vol": vol,
            "threshold": threshold,
            "sma_trend": sma_trend,
            "roll_max_drop": roll_max_drop,
            "weekend_window": is_weekend_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_n, drop_k, vol_n, trend_n, hold_max):
    ind = indicators(df, drop_n, drop_k, vol_n, trend_n, hold_max)
    close = df["close"]

    drop_cond = ind["cum_ret"] < ind["threshold"]
    trend_cond = close > ind["sma_trend"]
    weekend_cond = ind["weekend_window"] > 0

    entry_cond = (weekend_cond & drop_cond & trend_cond).fillna(False).to_numpy()

    close_vals = close.to_numpy()
    sma_vals = ind["sma_trend"].to_numpy()
    roll_max_vals = ind["roll_max_drop"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    entry_roll_max = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            exit_signal = False

            if bars_in_pos >= hold_max:
                exit_signal = True
            elif not np.isnan(entry_roll_max) and close_vals[i] > entry_roll_max:
                exit_signal = True
            elif not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_signal = True

            if exit_signal:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
                entry_roll_max = np.nan
        else:
            if entry_cond[i]:
                entries[i] = True
                in_pos = True
                bars_in_pos = 0
                entry_roll_max = roll_max_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s