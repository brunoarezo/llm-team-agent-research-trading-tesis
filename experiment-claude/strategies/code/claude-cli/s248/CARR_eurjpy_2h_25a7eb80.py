import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (30, 150, "int"),
    "n_atr": (5, 30, "int"),
    "ventana_pct": (40, 250, "int"),
    "q_contraccion": (0.15, 0.55, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_tendencia, n_atr, ventana_pct, q_contraccion, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    atr_percentil = atr.rolling(ventana_pct, min_periods=ventana_pct).quantile(
        q_contraccion
    )

    estructura_alcista = close > sma_tendencia
    rango_comprimido = atr < atr_percentil
    momentum_positivo = close > prev_close

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["atr_percentil"] = atr_percentil
    out["estructura_alcista"] = estructura_alcista
    out["rango_comprimido"] = rango_comprimido
    out["momentum_positivo"] = momentum_positivo
    return out


def generate_signals(df, n_tendencia, n_atr, ventana_pct, q_contraccion, hold_bars):
    ind = indicators(
        df,
        n_tendencia=n_tendencia,
        n_atr=n_atr,
        ventana_pct=ventana_pct,
        q_contraccion=q_contraccion,
        hold_bars=hold_bars,
    )

    entries = (
        ind["estructura_alcista"]
        & ind["rango_comprimido"]
        & ind["momentum_positivo"]
    ).fillna(False)

    close = df["close"]
    sma_tendencia = ind["sma_tendencia"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        deadline = min(pos + hold_bars, n - 1)
        exit_pos = deadline

        for j in range(pos + 1, deadline + 1):
            sma_j = sma_tendencia.iloc[j]
            if pd.notna(sma_j) and close.iloc[j] < sma_j:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits