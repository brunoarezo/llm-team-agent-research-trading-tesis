import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_len": (10, 100, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "exit_len": (5, 35, "int"),
    "hold_bars": (10, 120, "int"),
}


def indicators(df, don_len, vol_mult, exit_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Canal de ruptura al alza: máximo de las don_len barras ANTERIORES (sin la actual)
    donchian_high = close.shift(1).rolling(don_len, min_periods=don_len).max()

    # Canal de salida: mínimo de las exit_len barras ANTERIORES (sin la actual)
    exit_low = close.shift(1).rolling(exit_len, min_periods=exit_len).min()

    # Media de volumen de tics sobre don_len barras, sin incluir la barra actual
    vol_avg = volume.shift(1).rolling(don_len, min_periods=don_len).mean()
    vol_ratio = volume / vol_avg

    # Volatilidad realizada: desviación estándar de los retornos logarítmicos sobre don_len barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(don_len, min_periods=don_len).std()

    # Mediana móvil de la volatilidad realizada sobre las últimas 500 barras (histórico, sin futuro)
    vol_median = realized_vol.rolling(500, min_periods=don_len).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["vol_ratio"] = vol_ratio
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["breakout_strength"] = close - donchian_high
    return out


def generate_signals(df, don_len, vol_mult, exit_len, hold_bars):
    close = df["close"]
    ind = indicators(df, don_len, vol_mult, exit_len, hold_bars)

    breakout = close > ind["donchian_high"]
    activity_ok = ind["vol_ratio"] > vol_mult
    vol_regime_ok = ind["realized_vol"] > ind["vol_median"]

    raw_entry = (breakout & activity_ok & vol_regime_ok).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    exit_low = ind["exit_low"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_in_trade = 0
    close_arr = close.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            failed_breakout = (not np.isnan(exit_low[i])) and (close_arr[i] < exit_low[i])
            time_stop = bars_in_trade >= hold_bars
            if failed_breakout or time_stop:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits