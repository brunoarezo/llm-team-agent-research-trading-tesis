import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "k_rango": (1.3, 3.0, "float"),
    "mult_vol": (1.3, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, k_rango, mult_vol, hold_max):
    atr = _atr(df, atr_n)
    rango = df["high"] - df["low"]
    rango_norm = rango / atr

    close_pos = (df["close"] - df["low"]) / rango.replace(0, np.nan)

    vol_mediana = df["volume"].rolling(100, min_periods=100).median()
    vol_ratio = df["volume"] / vol_mediana

    bajista = (df["close"] < df["open"]).astype(float)

    salida_ref = df["close"].rolling(hold_max, min_periods=1).max().shift(1)
    stop_ref = df["low"] - 0.5 * atr

    out = pd.DataFrame({
        "atr": atr,
        "rango_norm": rango_norm,
        "close_pos": close_pos,
        "vol_ratio": vol_ratio,
        "bajista": bajista,
        "salida_ref": salida_ref,
        "stop_ref": stop_ref,
    }, index=df.index)
    return out


def generate_signals(df, atr_n, k_rango, mult_vol, hold_max):
    ind = indicators(df, atr_n, k_rango, mult_vol, hold_max)

    cond_rango = ind["rango_norm"] > k_rango
    cond_bajista = df["close"] < df["open"]
    cond_close_pos = ind["close_pos"] < 0.35
    cond_vol = ind["vol_ratio"] > mult_vol

    setup = cond_rango & cond_bajista & cond_close_pos & cond_vol
    setup = setup.fillna(False)

    # Entrada en la apertura de t+1 => la señal de entrada se marca en la barra
    # siguiente a la barra de capitulación (setup detectado con datos ya cerrados en t).
    entries = setup.shift(1, fill_value=False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    low_at_setup = df["low"].shift(1).to_numpy()  # low(t) visto desde la barra de entrada t+1
    atr_arr = ind["atr"].shift(1).to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    stop_level = np.nan
    bars_since_setup_max = None  # referencia de "máximo de las hold_max barras previas a la entrada"

    for i in range(n):
        if not in_pos:
            if entries_arr[i]:
                in_pos = True
                entry_idx = i
                stop_level = low_at_setup[i] - 0.5 * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
                start_ref = max(0, i - hold_max)
                bars_since_setup_max = df["close"].iloc[start_ref:i].max() if i > start_ref else -np.inf
                if pd.isna(bars_since_setup_max):
                    bars_since_setup_max = -np.inf
        else:
            held = i - entry_idx
            cond_target = close_arr[i] > bars_since_setup_max
            cond_time = held >= hold_max
            cond_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)

            if cond_target or cond_time or cond_stop:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                stop_level = np.nan
                bars_since_setup_max = None

    exits = pd.Series(exits, index=df.index)

    return entries.astype(bool), exits.astype(bool)