import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (12, 21, "int"),
    "tcen_max": (0.37, 0.52, "float"),
}


def _atr20(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(20).mean()


def indicators(df, n, tcen_max):
    close = df["close"]
    atr20 = _atr20(df)

    # escalones de cierre y escalones bajistas
    r = close.diff()
    d = (-r).clip(lower=0.0)

    # pesos temporales normalizados u_t = (t-0.5)/n, t=1..n (t=n es la barra de señal)
    idx = np.arange(1, n + 1)
    u = (idx - 0.5) / n

    def weighted_centroid(window_d):
        s = window_d.sum()
        if s <= 0:
            return np.nan
        return float(np.dot(u, window_d.values)) / s

    tcen = d.rolling(n).apply(weighted_centroid, raw=False)

    # magnitud: caida respecto al cierre de n barras atras
    close_n_ago = close.shift(n - 1)
    drop = close - close_n_ago

    # al menos 3 escalones bajistas estrictamente positivos en la ventana
    n_bajistas = (d > 0).rolling(n).sum()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["drop"] = drop
    out["tcen"] = tcen
    out["n_bajistas"] = n_bajistas
    return out


def generate_signals(df, n, tcen_max):
    close = df["close"]
    ind = indicators(df, n, tcen_max)

    atr20 = ind["atr20"]
    drop = ind["drop"]
    tcen = ind["tcen"]
    n_bajistas = ind["n_bajistas"]

    magnitud_ok = (drop <= -0.8 * atr20) & (n_bajistas >= 3)
    textura_ok = tcen <= tcen_max

    raw_entry = magnitud_ok & textura_ok & atr20.notna() & tcen.notna()

    n_rows = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    pending_entry_signal = False
    pending_exit_signal = False

    for i in range(n_rows):
        # ejecutar ordenes pendientes al abrir esta barra (apertura operable)
        if pending_entry_signal and not in_position:
            entries.iloc[i] = True
            in_position = True
            entry_price = df["open"].iloc[i]
            entry_atr = atr20.iloc[i - 1] if i > 0 else atr20.iloc[i]
            bars_in_trade = 0
            pending_entry_signal = False
        elif pending_exit_signal and in_position:
            exits.iloc[i] = True
            in_position = False
            entry_price = np.nan
            entry_atr = np.nan
            bars_in_trade = 0
            pending_exit_signal = False

        # evaluar condiciones a cierre de la barra actual, para ejecutar en la siguiente apertura
        if in_position:
            bars_in_trade += 1
            c = close.iloc[i]
            stop_hit = (not np.isnan(entry_atr)) and (c <= entry_price - 2.0 * entry_atr)
            target_hit = (not np.isnan(entry_atr)) and (c >= entry_price + 1.5 * entry_atr)
            time_hit = bars_in_trade >= 11
            if stop_hit or target_hit or time_hit:
                pending_exit_signal = True
        else:
            if raw_entry.iloc[i]:
                pending_entry_signal = True

    return entries, exits