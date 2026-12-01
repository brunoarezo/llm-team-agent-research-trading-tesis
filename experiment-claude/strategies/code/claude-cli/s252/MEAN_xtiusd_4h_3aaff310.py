import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajistas": (2, 8, "int"),
    "factor_vol": (0.3, 1.2, "float"),
    "vol_lookback": (10, 60, "int"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_bajistas, factor_vol, vol_lookback, ma_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    volume = df["volume"]

    # Racha de barras bajistas consecutivas (close < open) que terminan en la barra actual.
    is_bearish = (close < open_).astype(int)
    is_bullish_or_flat = (close >= open_).astype(int)
    reset_groups = is_bullish_or_flat.cumsum()
    consecutive_bearish = is_bearish.groupby(reset_groups).cumsum()

    # Actividad de tics/volumen: media corta (de la secuencia) vs media larga (norma).
    vol_ma_short = volume.rolling(window=n_bajistas, min_periods=n_bajistas).mean()
    vol_ma_long = volume.rolling(window=vol_lookback, min_periods=vol_lookback).mean()

    # Media móvil de referencia de tendencia.
    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Máximo de la secuencia de n_bajistas barras (incluye la barra de señal), usado como
    # nivel de reversión para la salida.
    high_max_seq = high.rolling(window=n_bajistas, min_periods=n_bajistas).max()

    out = pd.DataFrame(
        {
            "consecutive_bearish": consecutive_bearish,
            "vol_ma_short": vol_ma_short,
            "vol_ma_long": vol_ma_long,
            "ma_close": ma_close,
            "high_max_seq": high_max_seq,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bajistas, factor_vol, vol_lookback, ma_n, hold_max):
    close = df["close"]
    ind = indicators(df, n_bajistas, factor_vol, vol_lookback, ma_n, hold_max)

    cond_a = ind["consecutive_bearish"] >= n_bajistas
    cond_b = ind["vol_ma_short"] < (factor_vol * ind["vol_ma_long"])
    cond_c = close < ind["ma_close"]

    raw_entry = (cond_a & cond_b & cond_c).fillna(False)

    high_max_seq = ind["high_max_seq"]
    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    high_target_vals = high_max_seq.to_numpy()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    target_high = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                target_high = high_target_vals[i]
                bars_since_entry = 0
                entries_list[i] = True
        else:
            bars_since_entry += 1
            breakout = (not np.isnan(target_high)) and (close_vals[i] > target_high)
            timed_out = bars_since_entry >= hold_max
            if breakout or timed_out:
                exits_list[i] = True
                in_position = False
                target_high = np.nan

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits