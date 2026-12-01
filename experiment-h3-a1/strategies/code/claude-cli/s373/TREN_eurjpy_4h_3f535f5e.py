import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "ma_rapida": (10, 40, "int"),
    "ma_lenta": (40, 100, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, n_canal, ma_rapida, ma_lenta, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(n_canal).max().shift(1)
    donchian_low_mitad = low.rolling(max(int(n_canal // 2), 1)).min().shift(1)

    ma_fast = close.rolling(ma_rapida).mean()
    ma_slow = close.rolling(ma_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_mitad"] = donchian_low_mitad
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["atr"] = atr
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, n_canal, ma_rapida, ma_lenta, atr_mult):
    ind = indicators(df, n_canal, ma_rapida, ma_lenta, atr_mult)
    close = df["close"]

    tendencia_alcista = ind["ma_fast"] > ind["ma_slow"]
    ruptura = close > ind["donchian_high"]
    entries = (ruptura & tendencia_alcista).fillna(False)

    atr = ind["atr"]

    n = len(close)
    in_position = False
    max_desde_entrada = np.nan
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values
    low_mitad_vals = ind["donchian_low_mitad"].values

    for i in range(n):
        if in_position:
            if close_vals[i] > max_desde_entrada or np.isnan(max_desde_entrada):
                max_desde_entrada = close_vals[i] if np.isnan(max_desde_entrada) else max(max_desde_entrada, close_vals[i])

            atr_actual = atr_vals[i]
            trailing_stop = (
                max_desde_entrada - atr_mult * atr_actual
                if not np.isnan(atr_actual)
                else np.nan
            )

            salida_trailing = (not np.isnan(trailing_stop)) and (close_vals[i] < trailing_stop)
            salida_canal = (not np.isnan(low_mitad_vals[i])) and (close_vals[i] < low_mitad_vals[i])

            if salida_trailing or salida_canal:
                exits.iloc[i] = True
                in_position = False
                max_desde_entrada = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                max_desde_entrada = close_vals[i]

    return entries, exits