import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_lookback": (3, 20, "int"),
    "k_sigma": (0.5, 3.5, "float"),
    "hold_max": (5, 80, "int"),
    "stop_k": (0.5, 4.0, "float"),
}


def indicators(df, ret_lookback, k_sigma, hold_max, stop_k):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas ret_lookback barras (causal: usa close.shift)
    ret_block = close.pct_change(ret_lookback)

    # Desviacion tipica de esos retornos de bloque, calculada sobre las ultimas 200 barras
    std_200 = ret_block.rolling(200).std()

    # Volumen de tics medio de las ultimas ret_lookback barras, comparado con la
    # mediana de esa misma medida sobre las ultimas 200 barras (libro delgado)
    vol_avg = volume.rolling(ret_lookback).mean()
    vol_median_200 = vol_avg.rolling(200).median()

    # Minimo estructural de las ultimas 100 barras (evita rupturas estructurales)
    low_min_100 = low.rolling(100).min()

    # Nivel de cierre de referencia, ret_lookback barras atras (para la reversion)
    ref_close = close.shift(ret_lookback)

    # Umbral de entrada y nivel de stop expresados en precio, para inspeccion
    entry_threshold = -k_sigma * std_200
    stop_level = close * (1.0 - stop_k * std_200)

    out = pd.DataFrame(
        {
            "ret_block": ret_block,
            "std_200": std_200,
            "vol_avg": vol_avg,
            "vol_median_200": vol_median_200,
            "low_min_100": low_min_100,
            "ref_close": ref_close,
            "entry_threshold": entry_threshold,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_lookback, k_sigma, hold_max, stop_k):
    close = df["close"]
    ind = indicators(df, ret_lookback, k_sigma, hold_max, stop_k)

    ret_block = ind["ret_block"]
    std_200 = ind["std_200"]
    vol_avg = ind["vol_avg"]
    vol_median_200 = ind["vol_median_200"]
    low_min_100 = ind["low_min_100"]

    n = len(df)
    close_vals = close.to_numpy()

    # Condicion de entrada candidata (vectorizada, solo depende del pasado/presente)
    raw_entry = (
        (ret_block < (-k_sigma * std_200))
        & (vol_avg < vol_median_200)
        & (close > low_min_100)
    )
    raw_entry = raw_entry.fillna(False).to_numpy()

    ref_close_vals = ind["ref_close"].to_numpy()
    std_200_vals = std_200.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_ref_close = np.nan
    entry_std = np.nan

    for i in range(n):
        if in_position:
            price_now = close_vals[i]
            bars_held = i - entry_idx

            recovered = (not np.isnan(entry_ref_close)) and (price_now >= entry_ref_close)
            timed_out = bars_held >= hold_max
            stop_hit = (not np.isnan(entry_std)) and (
                price_now <= entry_price * (1.0 - stop_k * entry_std)
            )

            if recovered or timed_out or stop_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_ref_close = np.nan
                entry_std = np.nan
        else:
            if raw_entry[i] and not np.isnan(ref_close_vals[i]) and not np.isnan(std_200_vals[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_ref_close = ref_close_vals[i]
                entry_std = std_200_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s