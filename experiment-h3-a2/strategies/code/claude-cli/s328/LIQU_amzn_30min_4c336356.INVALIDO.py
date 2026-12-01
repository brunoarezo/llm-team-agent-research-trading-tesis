import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),        # ventana para medianas de rango y volumen
    "rango_mult": (1.2, 4.0, "float"), # múltiplo de rango extremo
    "vol_mult": (1.0, 4.0, "float"),   # múltiplo de volumen (tics) disparado
    "close_pos_max": (0.15, 0.5, "float"),  # techo de posición del cierre dentro del rango de la barra
    "hold_max": (2, 15, "int"),        # barras máximas en posición
}


def _session_day_and_lastbar(df):
    """Devuelve (day, is_last_bar_of_day) sin usar información futura de precios.
    Se apoya solo en la estructura de calendario (fecha de cada barra), no en
    valores de mercado posteriores."""
    day = pd.Series(df.index.date, index=df.index)
    day_size = day.groupby(day).transform("size")
    cumcount = day.groupby(day).cumcount() + 1
    is_last_bar = cumcount == day_size
    return day, is_last_bar


def indicators(df, rango_n, rango_mult, vol_mult, close_pos_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low

    # Medianas calculadas SOLO con barras pasadas (shift(1) excluye la barra actual)
    median_range = bar_range.rolling(rango_n, min_periods=rango_n).median().shift(1)
    median_volume = volume.rolling(rango_n, min_periods=rango_n).median().shift(1)

    range_ratio = bar_range / median_range.replace(0, np.nan)
    vol_ratio = volume / median_volume.replace(0, np.nan)

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    bearish = (close < open_).astype(float)

    day, is_last_bar = _session_day_and_lastbar(df)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = range_ratio
    out["median_volume"] = median_volume
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["bearish"] = bearish
    out["is_last_bar_of_day"] = is_last_bar.astype(float)
    return out


def generate_signals(df, rango_n, rango_mult, vol_mult, close_pos_max, hold_max):
    ind = indicators(df, rango_n, rango_mult, vol_mult, close_pos_max, hold_max)
    high = df["high"]
    close = df["close"]

    day, is_last_bar = _session_day_and_lastbar(df)

    cond_bearish = ind["bearish"] > 0.5
    cond_range = ind["range_ratio"] > rango_mult
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_close_pos = ind["close_pos"] < close_pos_max
    cond_not_last_bar = ~is_last_bar
    cond_valid = ind["median_range"].notna() & ind["median_volume"].notna() & ind["bar_range"].gt(0)

    entry_candidate = (
        cond_bearish
        & cond_range
        & cond_vol
        & cond_close_pos
        & cond_not_last_bar
        & cond_valid
    ).to_numpy()

    n = len(df)
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    is_last_bar_arr = is_last_bar.to_numpy()
    day_arr = day.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    entry_day = None
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_target = close_arr[i] > entry_high
            hit_hold_max = bars_since_entry >= hold_max
            hit_session_end = is_last_bar_arr[i] or (day_arr[i] != entry_day)

            if hit_target or hit_hold_max or hit_session_end:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                entry_day = None
                bars_since_entry = 0
        else:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                entry_high = high_arr[i]
                entry_day = day_arr[i]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s