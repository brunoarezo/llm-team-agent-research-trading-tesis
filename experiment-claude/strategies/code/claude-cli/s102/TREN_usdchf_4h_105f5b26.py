import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 60, "int"),
    "vol_n": (5, 30, "int"),
    "vol_pct": (20.0, 60.0, "float"),
    "exit_n": (5, 30, "int"),
    "max_bars": (100, 400, "int"),
}


def indicators(df, donchian_n, vol_n, vol_pct, exit_n, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de entrada: máximo de las últimas donchian_n barras, excluyendo la actual
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Canal de salida: mínimo de las últimas exit_n barras, excluyendo la actual
    exit_low = low.rolling(exit_n).min().shift(1)

    # Volatilidad realizada: desviación estándar de retornos logarítmicos de vol_n barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    # Percentil móvil de esa volatilidad sobre las últimas 250 barras (solo pasado, min_periods evita ventana vacía)
    vol_percentile_value = realized_vol.rolling(250, min_periods=50).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0, raw=False
    )

    # Umbral de compresión: nivel de volatilidad correspondiente al percentil vol_pct dentro de la ventana de 250
    vol_threshold = realized_vol.rolling(250, min_periods=50).quantile(vol_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["realized_vol"] = realized_vol
    out["vol_percentile_value"] = vol_percentile_value
    out["vol_threshold"] = vol_threshold
    out["is_compressed"] = realized_vol < vol_threshold
    return out


def generate_signals(df, donchian_n, vol_n, vol_pct, exit_n, max_bars):
    ind = indicators(df, donchian_n, vol_n, vol_pct, exit_n, max_bars)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    compressed = ind["is_compressed"]

    entries = (breakout & compressed).fillna(False)

    breakdown = close < ind["exit_low"]

    # Salida por tiempo: se calcula por barras desde la última entrada,
    # usando únicamente información pasada (sin lookahead), acumulando
    # un contador que se reinicia en cada nueva entrada.
    entries_idx = np.where(entries.values)[0]
    bars_since_entry = np.full(len(df), np.nan)
    last_entry_pos = -1
    for i in range(len(df)):
        if entries.values[i]:
            last_entry_pos = i
        if last_entry_pos >= 0:
            bars_since_entry[i] = i - last_entry_pos

    time_exit = pd.Series(bars_since_entry >= max_bars, index=df.index).fillna(False)

    exits = (breakdown.fillna(False) | time_exit)

    return entries, exits