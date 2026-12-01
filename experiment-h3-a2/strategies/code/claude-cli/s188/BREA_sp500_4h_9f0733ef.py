import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_pct": (50.0, 95.0, "float"),
    "atr_mult": (0.8, 1.6, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, vol_pct, atr_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de ruptura: el más alto de las donchian_n barras PREVIAS (excluye la actual)
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Mínimo de salida (trailing): la mitad de la ventana, también sobre barras previas
    exit_window = max(int(donchian_n // 2), 2)
    donchian_low_exit = low.rolling(window=exit_window, min_periods=exit_window).min().shift(1)

    # ATR(14) clásico
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()
    atr_ma50 = atr14.rolling(window=50, min_periods=50).mean()

    # Percentil de participación (proxy de actividad de tics = volumen) dentro de las
    # últimas 100 barras, calculado solo con datos hasta la barra actual (incluida).
    def _rank_last(arr):
        n = len(arr)
        if n < 2:
            return np.nan
        current = arr[-1]
        past = arr[:-1]
        return float((past < current).sum()) / float(n - 1)

    vol_percentile = (
        volume.rolling(window=100, min_periods=100).apply(_rank_last, raw=True) * 100.0
    )

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr14"] = atr14
    out["atr_ma50"] = atr_ma50
    out["atr_ratio"] = atr14 / atr_ma50
    out["vol_percentile"] = vol_percentile
    return out


def generate_signals(df, donchian_n, vol_pct, atr_mult, hold_max):
    ind = indicators(df, donchian_n, vol_pct, atr_mult, hold_max)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    participation_ok = ind["vol_percentile"] >= vol_pct
    vol_contained = ind["atr14"] < (atr_mult * ind["atr_ma50"])

    entries = (breakout_up & participation_ok & vol_contained).fillna(False)

    # Salida por trailing Donchian
    trailing_stop = (close < ind["donchian_low_exit"]).fillna(False)

    # Salida por tiempo máximo en posición, contado desde la última señal de entrada
    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = np.where(entries.to_numpy(), idx_arr, np.nan)
    last_entry_idx = pd.Series(entry_idx, index=df.index).ffill()
    bars_since_entry = idx_arr - last_entry_idx.to_numpy()
    time_exit = pd.Series(
        (~np.isnan(last_entry_idx.to_numpy())) & (bars_since_entry >= hold_max),
        index=df.index,
    )

    exits = (trailing_stop | time_exit).fillna(False)

    return entries, exits