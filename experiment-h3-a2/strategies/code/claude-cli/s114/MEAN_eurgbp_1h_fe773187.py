import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "ma_regime": (60, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
}


def indicators(df, ma_n, atr_n, ma_regime, z_entry, z_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    z = (close - sma) / atr.replace(0, np.nan)

    sma_regime = close.rolling(ma_regime).mean()

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["z"] = z
    out["sma_regime"] = sma_regime
    out["hour"] = hour
    out["z_entry_level"] = -z_entry
    out["z_exit_level"] = -z_exit
    return out


def generate_signals(df, ma_n, atr_n, ma_regime, z_entry, z_exit):
    # Ventana horaria de fijación europea fija (07:00-11:00 UTC),
    # coherente con la lógica de la idea: no se declara como parámetro
    # libre porque no está pensada para optimizarse, es la franja horaria
    # donde ocurre el flujo corporativo.
    h_ini = 7
    win_h = 4
    z_stop = z_entry + 1.5
    hold_max = 12

    ind = indicators(df, ma_n, atr_n, ma_regime, z_entry, z_exit)
    close = df["close"]
    z = ind["z"]
    sma_regime = ind["sma_regime"]
    hour = ind["hour"]

    in_window = (hour >= h_ini) & (hour < (h_ini + win_h))
    regime_up = close > sma_regime

    valid = z.notna() & sma_regime.notna()

    raw_entry = (z < -z_entry) & in_window & regime_up & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position = False
    bars_in_pos = 0

    z_vals = z.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n):
        if not position:
            if raw_entry_vals[i]:
                entries[i] = True
                position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            zi = z_vals[i]
            do_exit = False
            if not np.isnan(zi):
                if zi > -z_exit:
                    do_exit = True
                elif zi < -z_stop:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits[i] = True
                position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits