import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "n_tendencia": (20, 150, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, exp_mult, n_tendencia, hold_bars):
    rng = df["high"] - df["low"]
    avg_rng = rng.rolling(window=n_atr, min_periods=n_atr).mean()
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    expansion_ratio = rng / avg_rng
    bajista = df["close"] < df["open"]
    sobre_tendencia = df["close"] > sma_tendencia

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["expansion_ratio"] = expansion_ratio
    out["sma_tendencia"] = sma_tendencia
    out["bajista"] = bajista.astype(float)
    out["sobre_tendencia"] = sobre_tendencia.astype(float)
    return out


def generate_signals(df, n_atr, exp_mult, n_tendencia, hold_bars):
    ind = indicators(df, n_atr, exp_mult, n_tendencia, hold_bars)

    condicion_expansion = ind["expansion_ratio"] > exp_mult
    condicion_bajista = ind["bajista"] > 0.5
    condicion_tendencia = ind["sobre_tendencia"] > 0.5

    entries = condicion_expansion & condicion_bajista & condicion_tendencia
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        signal_high = high.iloc[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_hecha = False
        # buscar salida anticipada: close supera el high de la barra de señal
        for j in range(i + 1, limite_tiempo + 1):
            if close.iloc[j] > signal_high:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite_tiempo] = True

    return entries, exits