import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),          # periodo de la media/banda de referencia
    "k_band": (0.5, 3.0, "float"),    # multiplicador de desviacion estandar de la banda
    "atr_n": (5, 30, "int"),          # periodo del ATR (rango normal)
    "range_mult": (0.4, 2.0, "float"),# umbral de rango de la barra de señal vs ATR
    "hold_max": (5, 60, "int"),       # barras maximas en posicion
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, ma_n, k_band, atr_n, range_mult, hold_max):
    close = df["close"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = sma - k_band * std

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = df["high"] - df["low"]
    range_atr_ratio = bar_range / atr

    down_bar = close < close.shift(1)
    # racha de barras bajistas consecutivas (indicador continuo/ordinal)
    group = (~down_bar).cumsum()
    down_streak = down_bar.groupby(group).cumcount() + 1
    down_streak = down_streak.where(down_bar, 0).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_atr_ratio"] = range_atr_ratio
    out["down_streak"] = down_streak
    out["close_minus_band"] = close - lower_band
    return out


def generate_signals(df, ma_n, k_band, atr_n, range_mult, hold_max):
    ind = indicators(df, ma_n, k_band, atr_n, range_mult, hold_max)
    close = df["close"]

    three_down = ind["down_streak"] >= 3
    below_band = close < ind["lower_band"]
    narrow_range = ind["range_atr_ratio"] < range_mult

    raw_entry = (three_down & below_band & narrow_range).fillna(False)
    exit_signal = (close > ind["sma"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_signal.iloc[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits