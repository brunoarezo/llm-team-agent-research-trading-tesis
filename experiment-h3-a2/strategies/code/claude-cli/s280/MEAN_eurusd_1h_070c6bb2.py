import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),        # barras consecutivas de cierre a la baja exigidas
    "n_media": (10, 40, "int"),    # ventana de la media y de la desviacion de retornos
    "k": (1.0, 3.0, "float"),      # multiplicador de la banda de desviacion
    "atr_mult": (0.8, 2.0, "float"),  # exigencia de rango de la barra vs rango medio previo
    "hold_max": (4, 24, "int"),    # barras maximas de mantenimiento de la posicion
}


def indicators(df, n_seq, n_media, k, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    returns = close.pct_change()
    sma = close.rolling(n_media, min_periods=n_media).mean()
    std_ret = returns.rolling(n_media, min_periods=n_media).std()
    lower_band = sma - k * std_ret * close

    down_bar = (close.diff() < 0).astype(float)
    seq_down_count = down_bar.rolling(n_seq, min_periods=n_seq).sum()
    is_seq_down = (seq_down_count >= n_seq).astype(float)

    bar_range = high - low
    # media de rangos de las n_media barras PREVIAS (excluye la barra actual
    # de su propio promedio, sin usar informacion futura)
    avg_range_prior = bar_range.shift(1).rolling(n_media, min_periods=n_media).mean()
    range_ratio = bar_range / avg_range_prior

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std_ret"] = std_ret
    out["lower_band"] = lower_band
    out["seq_down_count"] = seq_down_count
    out["is_seq_down"] = is_seq_down
    out["bar_range"] = bar_range
    out["avg_range_prior"] = avg_range_prior
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, n_seq, n_media, k, atr_mult, hold_max):
    ind = indicators(df, n_seq, n_media, k, atr_mult, hold_max)

    close = df["close"]
    sma = ind["sma"]
    lower_band = ind["lower_band"]
    is_seq_down = ind["is_seq_down"] > 0.5
    range_ratio = ind["range_ratio"]

    raw_entry_cond = is_seq_down & (close < lower_band) & (range_ratio > atr_mult)
    raw_entry_cond = raw_entry_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_vals = sma.values
    cond_vals = raw_entry_cond.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_i = sma_vals[i]
            cross_up = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            time_exit = bars_in_trade >= hold_max
            if cross_up or time_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if cond_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits