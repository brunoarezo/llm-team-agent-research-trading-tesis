import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.5, 4.0, "float"),
    "n_gap": (10, 80, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_bars": (2, 15, "int"),
    "body_frac": (0.0, 0.8, "float"),
}


def indicators(df, gap_mult, n_gap, stop_atr, hold_bars, body_frac):
    # --- Identificación de la primera barra de cada sesión (apertura local) ---
    # El cambio de fecha calendario marca el corte con mayor salto temporal del
    # día para un índice con sesión única diaria (Tokio): es causal porque solo
    # compara la marca de tiempo de la barra actual con la de la barra previa.
    day = pd.Series(df.index, index=df.index).dt.normalize()
    session_start = (day != day.shift(1))

    # --- Hueco de sesión: close de la primera barra vs close de la barra previa ---
    g = df["close"] / df["close"].shift(1) - 1.0

    # --- Desviación típica histórica del hueco, usando solo huecos ya ocurridos ---
    gap_sub = g[session_start]
    gap_std_sub = gap_sub.rolling(window=n_gap, min_periods=n_gap).std().shift(1)
    gap_std = gap_std_sub.reindex(df.index)

    # --- ATR(14) causal (media simple del rango verdadero) ---
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # --- Fuerza de la barra de confirmación doméstica ---
    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    body_ratio = (df["close"] - df["open"]) / rng

    out = pd.DataFrame(index=df.index)
    out["session_start"] = session_start.astype(int)
    out["gap"] = g
    out["gap_std"] = gap_std
    out["atr14"] = atr14
    out["body_ratio"] = body_ratio
    return out


def generate_signals(df, gap_mult, n_gap, stop_atr, hold_bars, body_frac):
    ind = indicators(df, gap_mult, n_gap, stop_atr, hold_bars, body_frac)

    session_start = ind["session_start"].astype(bool)
    gap = ind["gap"]
    gap_std = ind["gap_std"]
    atr14 = ind["atr14"]
    body_ratio = ind["body_ratio"]

    gap_material = (
        (gap > 0.0)
        & gap_std.notna()
        & (gap_std > 0.0)
        & (gap > gap_mult * gap_std)
    )
    confirm = (df["close"] > df["open"]) & body_ratio.notna() & (body_ratio >= body_frac)
    atr_ready = atr14.notna()

    entry_signal = (session_start & gap_material & confirm & atr_ready).fillna(False).to_numpy()
    close_vals = df["close"].to_numpy(dtype=float)
    atr_vals = atr14.to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_trade = 0

    for i in range(n):
        if in_pos:
            bars_in_trade += 1
            stop_price = entry_price - stop_atr * entry_atr
            if close_vals[i] <= stop_price or bars_in_trade >= hold_bars:
                exits[i] = True
                in_pos = False
        else:
            if entry_signal[i] and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_pos = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits