import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_bars": (10, 30, "int"),
    "atr_short": (5, 12, "int"),
    "atr_long": (40, 90, "int"),
    "compress_mult": (0.6, 0.8, "float"),
    "target_atr": (1.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_bars, atr_short, atr_long, compress_mult, target_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr_s = tr.rolling(atr_short, min_periods=atr_short).mean()
    atr_l = tr.rolling(atr_long, min_periods=atr_long).mean()

    # Nivel de compresion: ratio del atr corto frente al atr largo
    compress_ratio = atr_s / atr_l

    # Canal de Donchian usando solo barras YA CERRADAS (shift(1) excluye la barra actual)
    donchian_high = high.rolling(donchian_bars, min_periods=donchian_bars).max().shift(1)
    donchian_low = low.rolling(donchian_bars, min_periods=donchian_bars).min().shift(1)

    # Indicador de si la compresion estaba vigente en la barra anterior
    was_compressed = (compress_ratio.shift(1) < compress_mult).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_s
    out["atr_long"] = atr_l
    out["compress_ratio"] = compress_ratio
    out["was_compressed"] = was_compressed
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["close"] = close
    return out


def generate_signals(df, donchian_bars, atr_short, atr_long, compress_mult, target_atr):
    ind = indicators(df, donchian_bars, atr_short, atr_long, compress_mult, target_atr)

    close = df["close"]
    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    was_compressed = ind["was_compressed"] > 0.5
    atr_long_val = ind["atr_long"]

    breakout_up = close > donchian_high
    entries = (breakout_up & was_compressed).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr_long = np.nan
    bars_in_trade = 0
    max_hold = donchian_bars * 3

    close_vals = close.values
    donchian_low_vals = donchian_low.values
    atr_long_vals = atr_long_val.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = (not np.isnan(donchian_low_vals[i])) and (close_vals[i] < donchian_low_vals[i])
            profit = close_vals[i] - entry_price
            target_hit = (not np.isnan(entry_atr_long)) and (profit >= target_atr * entry_atr_long)
            time_hit = bars_in_trade >= max_hold

            if stop_hit or target_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr_long = np.nan
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_atr_long = atr_long_vals[i]
                bars_in_trade = 0

    return entries, exits