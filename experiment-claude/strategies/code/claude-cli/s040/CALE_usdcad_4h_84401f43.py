import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 6, "int"),
    "n_arrastre": (10, 60, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "pct_bajo": (0.05, 0.40, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dia_semana, n_arrastre, k_atr, pct_bajo, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    drift_price = close - close.shift(n_arrastre)

    roll_min = low.rolling(window=n_arrastre, min_periods=n_arrastre).min()
    roll_max = high.rolling(window=n_arrastre, min_periods=n_arrastre).max()
    rango = (roll_max - roll_min).replace(0, np.nan)
    pos_pct = (close - roll_min) / rango

    sma_n = close.rolling(window=n_arrastre, min_periods=n_arrastre).mean()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["drift_price"] = drift_price
    out["drift_umbral"] = k_atr * atr20
    out["pos_pct"] = pos_pct
    out["sma_n"] = sma_n
    out["dayofweek"] = df.index.dayofweek
    return out


def generate_signals(df, dia_semana, n_arrastre, k_atr, pct_bajo, hold_bars):
    ind = indicators(df, dia_semana, n_arrastre, k_atr, pct_bajo, hold_bars)
    close = df["close"]

    es_dia = ind["dayofweek"] == dia_semana
    hora = df.index.hour
    ventana_hora = pd.Series(hora >= 16, index=df.index)

    arrastre_negativo = ind["drift_price"] < 0
    arrastre_fuerte = ind["drift_price"].abs() > ind["drift_umbral"]
    cierre_extremo = ind["pos_pct"] <= pct_bajo

    entries = es_dia & ventana_hora & arrastre_negativo & arrastre_fuerte & cierre_extremo
    entries = entries.fillna(False)

    exits_tiempo = entries.shift(hold_bars).fillna(False)
    exits_objetivo = (close > ind["sma_n"]).fillna(False)
    exits = (exits_tiempo | exits_objetivo).fillna(False)

    return entries.astype(bool), exits.astype(bool)