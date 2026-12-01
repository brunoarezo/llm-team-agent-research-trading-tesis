import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "ma_n": (20, 100, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "salida_n": (5, 40, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, break_n, ma_n, vol_mult, salida_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Canal de ruptura: máximo de cierre de las break_n barras PREVIAS (excluye la actual)
    prior_high_close = prev_close.rolling(break_n).max()

    # Media de tendencia sobre barras cerradas (incluye la actual, ya cerrada)
    ma = close.rolling(ma_n).mean()

    # Volumen "normal" = media de las 50 barras previas (excluye la actual)
    vol_ma50 = volume.shift(1).rolling(50).mean()
    vol_ratio = volume / vol_ma50

    # Canal de salida: mínimo de cierre de las salida_n barras PREVIAS
    exit_low = prev_close.rolling(salida_n).min()

    # ATR de 14 barras (True Range clásico, con cierre previo)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(
        {
            "prior_high_close": prior_high_close,
            "ma": ma,
            "vol_ma50": vol_ma50,
            "vol_ratio": vol_ratio,
            "exit_low": exit_low,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, break_n, ma_n, vol_mult, salida_n, atr_mult):
    ind = indicators(df, break_n, ma_n, vol_mult, salida_n, atr_mult)
    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["prior_high_close"]
    trend_filter = close > ind["ma"]
    vol_filter = volume > (vol_mult * ind["vol_ma50"])

    raw_entry = (breakout & trend_filter & vol_filter).fillna(False)
    raw_exit_channel = (close < ind["exit_low"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = ind["atr14"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_channel.to_numpy()

    in_position = False
    running_max = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                running_max = close_vals[i]
        else:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            atr = atr_vals[i]
            trailing_hit = (not np.isnan(atr)) and (
                close_vals[i] < (running_max - atr_mult * atr)
            )

            if raw_exit_vals[i] or trailing_hit:
                exits.iloc[i] = True
                in_position = False
                running_max = np.nan

    return entries, exits