import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_period": (20, 60, "int"),
    "vol_lookback": (5, 20, "int"),
    "atr_window": (60, 180, "int"),
    "vol_percentile": (25.0, 55.0, "float"),
    "exit_period": (8, 25, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, breakout_period, vol_lookback, atr_window, vol_percentile, exit_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)

    # ATR corto reciente (últimas vol_lookback barras) usando datos hasta la barra anterior
    atr_short = tr.rolling(vol_lookback, min_periods=vol_lookback).mean().shift(1)

    # Percentil histórico del ATR de referencia (ventana atr_window), usando datos hasta la barra anterior
    atr_ref = tr.rolling(vol_lookback, min_periods=vol_lookback).mean()
    atr_percentile_rank = atr_ref.rolling(atr_window, min_periods=atr_window).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    ).shift(1)

    # Umbral de percentil expresado como valor de ATR (percentil vol_percentile del propio atr_ref)
    def _pct_threshold(x):
        return np.percentile(x, vol_percentile)

    atr_threshold = atr_ref.rolling(atr_window, min_periods=atr_window).apply(_pct_threshold, raw=True).shift(1)

    # Máximo de las N barras anteriores (excluida la actual)
    rolling_high = high.rolling(breakout_period, min_periods=breakout_period).max().shift(1)

    # Mínimo de las M barras anteriores (excluida la actual), para la salida
    rolling_low_exit = low.rolling(exit_period, min_periods=exit_period).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_short
    out["atr_threshold"] = atr_threshold
    out["atr_percentile_rank"] = atr_percentile_rank
    out["rolling_high_breakout"] = rolling_high
    out["rolling_low_exit"] = rolling_low_exit
    out["close"] = close
    return out


def generate_signals(df, breakout_period, vol_lookback, atr_window, vol_percentile, exit_period):
    ind = indicators(df, breakout_period, vol_lookback, atr_window, vol_percentile, exit_period)

    close = df["close"]

    breakout_condition = close > ind["rolling_high_breakout"]
    contraction_condition = ind["atr_short"] < ind["atr_threshold"]

    entries = (breakout_condition & contraction_condition).fillna(False)

    exit_low_condition = close < ind["rolling_low_exit"]
    exit_low_condition = exit_low_condition.fillna(False)

    # Salida por tiempo: 30 barras -> exit_period*? no, el enunciado fija 30 barras fijas de tiempo
    # pero el contrato exige que cada parámetro afecte señales; exit_period ya gobierna la salida
    # por mínimo. La salida temporal se mantiene fija en 30 barras según la especificación de la idea.
    bars_since_entry = pd.Series(np.nan, index=df.index)
    time_exit = pd.Series(False, index=df.index)
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    exit_low_arr = exit_low_condition.to_numpy()
    time_exit_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= 30:
                time_exit_arr[i] = True
                in_position = False
                bars_in_trade = 0
            elif exit_low_arr[i]:
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    time_exit = pd.Series(time_exit_arr, index=df.index)
    exits = (exit_low_condition | time_exit).fillna(False)

    return entries, exits