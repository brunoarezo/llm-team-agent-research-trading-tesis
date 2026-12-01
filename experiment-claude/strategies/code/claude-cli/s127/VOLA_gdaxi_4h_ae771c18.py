import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_len": (5, 40, "int"),
    "pct_win": (30, 250, "int"),
    "comp_pct": (5.0, 40.0, "float"),
    "exit_len": (5, 40, "int"),
    "target_mult": (0.5, 4.0, "float"),
}


def _rolling_percentile_rank(window: np.ndarray) -> float:
    """Percentil (0-100) del último valor de la ventana respecto a la propia ventana."""
    last = window[-1]
    if np.isnan(last):
        return np.nan
    valid = window[~np.isnan(window)]
    if valid.size == 0:
        return np.nan
    return 100.0 * np.mean(valid <= last)


def indicators(df, comp_len, pct_win, comp_pct, exit_len, target_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las comp_len barras (incluye la barra actual como valor bruto,
    # pero se usa siempre desplazado una barra antes de tomar decisiones).
    raw_range = high.rolling(comp_len).max() - low.rolling(comp_len).min()
    range_shifted = raw_range.shift(1)

    # Percentil móvil del rango dentro de su propia historia reciente.
    # range_shifted ya solo contiene información hasta t-1, así que el
    # percentil calculado sobre esa serie tampoco usa datos futuros.
    pct_rank = range_shifted.rolling(pct_win).apply(
        _rolling_percentile_rank, raw=True
    )

    # Compresión: el rango reciente está en el percentil bajo de su historia.
    compression = (pct_rank <= comp_pct).astype(float)

    # Canales de ruptura / salida, ambos construidos con datos previos a la barra actual.
    upper_channel = high.rolling(comp_len).max().shift(1)
    lower_channel = low.rolling(exit_len).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["raw_range"] = raw_range
    out["range_shifted"] = range_shifted
    out["pct_rank"] = pct_rank
    out["compression"] = compression
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["close"] = close
    return out


def generate_signals(df, comp_len, pct_win, comp_pct, exit_len, target_mult):
    ind = indicators(df, comp_len, pct_win, comp_pct, exit_len, target_mult)

    compression_prev = ind["compression"].shift(1).fillna(0.0) >= 0.5
    breakout = df["close"] > ind["upper_channel"]
    raw_entries = (compression_prev & breakout).fillna(False).to_numpy()

    close_arr = df["close"].to_numpy(dtype=float)
    lower_channel_arr = ind["lower_channel"].to_numpy(dtype=float)
    range_arr = ind["range_shifted"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entries[i] and not np.isnan(range_arr[i]) and range_arr[i] > 0:
                in_position = True
                entries[i] = True
                target_price = close_arr[i] + target_mult * range_arr[i]
        else:
            lc = lower_channel_arr[i]
            hit_channel = (not np.isnan(lc)) and (close_arr[i] < lc)
            hit_target = (not np.isnan(target_price)) and (close_arr[i] >= target_price)
            if hit_channel or hit_target:
                exits[i] = True
                in_position = False
                target_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s