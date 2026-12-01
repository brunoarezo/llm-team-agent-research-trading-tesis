import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_mecha": (0.4, 0.8, "float"),
    "k_cierre": (0.45, 0.8, "float"),
    "k_rango": (1.2, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, k_mecha, k_cierre, k_rango, n_vol, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low).replace(0, np.nan)
    mecha_inf = np.minimum(open_, close) - low
    cuerpo_sup = high - np.maximum(open_, close)

    frac_mecha_inf = mecha_inf / rango
    frac_cierre = (close - low) / rango

    mediana_rango = rango.rolling(window=n_vol, min_periods=n_vol).median()
    mediana_volume = volume.rolling(window=n_vol, min_periods=n_vol).median()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mecha_inf"] = mecha_inf
    out["cuerpo_sup"] = cuerpo_sup
    out["frac_mecha_inf"] = frac_mecha_inf
    out["frac_cierre"] = frac_cierre
    out["mediana_rango"] = mediana_rango
    out["mediana_volume"] = mediana_volume
    out["rango_rel"] = rango / mediana_rango
    out["volume_rel"] = volume / mediana_volume
    return out


def generate_signals(df, k_mecha, k_cierre, k_rango, n_vol, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, k_mecha, k_cierre, k_rango, n_vol, hold_max)

    cond_a = ind["frac_mecha_inf"] >= k_mecha
    cond_b = ind["frac_cierre"] >= k_cierre
    cond_c = ind["rango"] >= (k_rango * ind["mediana_rango"])
    cond_d = volume >= ind["mediana_volume"]

    señal_barra = cond_a & cond_b & cond_c & cond_d
    señal_barra = señal_barra.fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente:
    # usamos la señal detectada en la barra anterior ya cerrada.
    entries = señal_barra.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_signal = high.shift(1)
    low_signal = low.shift(1)

    in_position = False
    entry_idx = -1
    signal_high = np.nan
    signal_low = np.nan

    close_vals = close.values
    high_sig_vals = high_signal.values
    low_sig_vals = low_signal.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                signal_high = high_sig_vals[i]
                signal_low = low_sig_vals[i]
        else:
            bars_held = i - entry_idx
            cond_tp = close_vals[i] >= signal_high
            cond_sl = close_vals[i] < signal_low
            cond_time = bars_held >= hold_max
            if cond_tp or cond_sl or cond_time:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                signal_high = np.nan
                signal_low = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits