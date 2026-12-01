import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 15, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "vol_mult": (1.5, 5.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_barras, k_sigma, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas n_barras barras (usa solo close pasado/actual)
    ret_n = close.pct_change(n_barras)

    # Desvest de ese mismo retorno n-barras, medida sobre las ultimas 500 barras (causal)
    std_n = ret_n.rolling(500, min_periods=100).std()

    # Umbral dinamico de caida
    threshold = -k_sigma * std_n

    # Mediana de volumen (tics) de las ultimas 200 barras, causal (incluye la barra actual)
    vol_median = volume.rolling(200, min_periods=50).median()
    vol_ratio = volume / vol_median

    # Posicion del cierre dentro del rango high-low de la propia barra
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    # Nivel de cierre previo al inicio de la cascada (t - n_barras), conocido en t
    pre_crash_close = close.shift(n_barras)

    return pd.DataFrame(
        {
            "ret_n": ret_n,
            "std_n": std_n,
            "threshold": threshold,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "pre_crash_close": pre_crash_close,
        },
        index=df.index,
    )


def generate_signals(df, n_barras, k_sigma, vol_mult, hold_bars):
    ind = indicators(df, n_barras, k_sigma, vol_mult, hold_bars)

    cond_a = ind["ret_n"] < ind["threshold"]
    cond_b = ind["vol_ratio"] > vol_mult
    cond_c = ind["close_pos"] < (1.0 / 3.0)

    entry_signal = (cond_a & cond_b & cond_c).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    std_n = ind["std_n"].to_numpy()
    pre_crash_close = ind["pre_crash_close"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = -np.inf
    target_level = np.inf

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                in_position = True
                entry_idx = i
                entry_price = close[i]

                sd = std_n[i]
                if np.isfinite(sd):
                    stop_level = entry_price * (1.0 - 2.0 * k_sigma * sd)
                else:
                    stop_level = -np.inf

                pcc = pre_crash_close[i]
                target_level = pcc if np.isfinite(pcc) else np.inf

                entries_arr[i] = True
        else:
            bars_held = i - entry_idx
            hit_time = bars_held >= hold_bars
            hit_target = close[i] >= target_level
            hit_stop = close[i] <= stop_level

            if hit_time or hit_target or hit_stop:
                exits_arr[i] = True
                in_position = False
                stop_level = -np.inf
                target_level = np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits