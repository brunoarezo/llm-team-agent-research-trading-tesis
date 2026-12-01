import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (5, 40, "int"),
    "salida_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, donchian_n, vol_mult, vol_n, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de las donchian_n barras PREVIAS (excluye la actual)
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Media de volumen de las vol_n barras PREVIAS (excluye la actual)
    vol_ma = volume.rolling(vol_n).mean().shift(1)

    # Canal de salida: mínimo de las salida_n barras PREVIAS (excluye la actual)
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    # ATR(14) clásico, usando solo información hasta la barra actual
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(14).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "vol_ma": vol_ma,
            "vol_threshold": vol_mult * vol_ma,
            "donchian_low_exit": donchian_low_exit,
            "atr": atr,
            "stop_distance": stop_atr * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, vol_mult, vol_n, salida_n, stop_atr):
    ind = indicators(df, donchian_n, vol_mult, vol_n, salida_n, stop_atr)

    close = df["close"]
    volume = df["volume"]

    # Condición de ruptura confirmada por aceleración de tics (volumen)
    breakout_raw = (close > ind["donchian_high"]) & (volume > ind["vol_threshold"])
    breakout_raw = breakout_raw.fillna(False)

    # Condición de salida por canal (rango más corto)
    channel_exit_raw = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr"].values
    breakout_vals = breakout_raw.values
    channel_exit_vals = channel_exit_raw.values

    in_position = False
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                in_position = True
                # El stop se fija con el ATR conocido en la propia barra de entrada
                atr_i = atr_vals[i]
                if np.isnan(atr_i):
                    stop_level = -np.inf
                else:
                    stop_level = close_vals[i] - stop_atr * atr_i
                entries.iloc[i] = True
        else:
            stop_hit = close_vals[i] < stop_level
            if stop_hit or channel_exit_vals[i]:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan

    return entries, exits