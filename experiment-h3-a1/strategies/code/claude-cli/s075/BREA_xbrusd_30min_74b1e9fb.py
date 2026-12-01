import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (100, 500, "int"),
    "atr_n": (7, 30, "int"),
    "squeeze_pct": (0.20, 0.60, "float"),
    "lookback_pct_mult": (2, 8, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, canal_len, atr_n, squeeze_pct, lookback_pct_mult, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian superior (largo) e inferior (mitad de longitud), usando solo barras previas a la actual
    donchian_high = high.rolling(canal_len).max().shift(1)
    half_len = max(int(canal_len // 2), 2)
    donchian_low_half = low.rolling(half_len).min().shift(1)

    # ATR clásico (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # ATR medido en la barra previa a la ruptura (no usa la barra actual)
    atr_prev = atr.shift(1)

    # Percentil rodante del ATR sobre una ventana de 4*canal_len barras, calculado
    # únicamente con información pasada (rolling().apply con datos hasta t-1)
    pct_window = int(lookback_pct_mult * canal_len)
    pct_window = max(pct_window, atr_n * 2)

    def _rank_last(x):
        # posición relativa del último valor de la ventana dentro de la propia ventana
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) < 2:
            return np.nan
        return (valid < valid[-1]).sum() / (len(valid) - 1) if len(valid) > 1 else np.nan

    atr_percentile = atr_prev.rolling(pct_window, min_periods=max(atr_n, 10)).apply(_rank_last, raw=True)

    # Máximo alcanzado desde la entrada se calcula en generate_signals (depende del estado de posición),
    # aquí exponemos el máximo continuo de close como referencia auxiliar
    running_max_close = close.cummax()

    out = pd.DataFrame({
        "donchian_high": donchian_high,
        "donchian_low_half": donchian_low_half,
        "atr": atr,
        "atr_prev": atr_prev,
        "atr_percentile": atr_percentile,
        "running_max_close": running_max_close,
    }, index=df.index)
    return out


def generate_signals(df, canal_len, atr_n, squeeze_pct, lookback_pct_mult, stop_atr):
    close = df["close"]
    ind = indicators(df, canal_len, atr_n, squeeze_pct, lookback_pct_mult, stop_atr)

    donchian_high = ind["donchian_high"]
    donchian_low_half = ind["donchian_low_half"]
    atr = ind["atr"]
    atr_percentile = ind["atr_percentile"]

    breakout = close > donchian_high
    squeeze = atr_percentile < squeeze_pct
    entries_raw = (breakout & squeeze).fillna(False)

    exit_channel_raw = (close < donchian_low_half).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_since_entry = np.nan
    atr_arr = atr.values
    close_arr = close.values
    entries_raw_arr = entries_raw.values
    exit_channel_arr = exit_channel_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                entries.iloc[i] = True
                in_position = True
                max_since_entry = close_arr[i]
        else:
            # actualizar máximo alcanzado desde la entrada (incluye la barra actual)
            if close_arr[i] > max_since_entry:
                max_since_entry = close_arr[i]

            stop_level = max_since_entry - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            hit_channel_exit = exit_channel_arr[i]

            if hit_channel_exit or hit_stop:
                exits.iloc[i] = True
                in_position = False
                max_since_entry = np.nan

    return entries, exits