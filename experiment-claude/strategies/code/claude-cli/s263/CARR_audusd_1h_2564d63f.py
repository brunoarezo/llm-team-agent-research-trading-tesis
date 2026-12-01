import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "pct_rango": (0.3, 0.7, "float"),
    "n_tendencia": (10, 60, "int"),
    "hora_entrada": (14, 22, "int"),
    "hold_bars": (4, 16, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_rango, pct_rango, n_tendencia, hora_entrada, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=n_rango, min_periods=n_rango).mean()

    # Percentil histórico (expandido, sin mirar al futuro) del ATR sobre sus
    # últimos 250 valores: rank normalizado dentro de la ventana móvil.
    def _rolling_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        return (x <= x[-1]).sum() / len(x)

    atr_pct_rank = atr.rolling(window=250, min_periods=n_rango + 5).apply(
        _rolling_rank, raw=True
    )

    ma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["ma_tendencia"] = ma_tendencia
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, n_rango, pct_rango, n_tendencia, hora_entrada, hold_bars):
    ind = indicators(df, n_rango, pct_rango, n_tendencia, hora_entrada, hold_bars)

    regimen_contenido = ind["atr_pct_rank"] < pct_rango
    sobre_tendencia = df["close"] > ind["ma_tendencia"]

    entries = ind["es_hora_entrada"] & regimen_contenido & sobre_tendencia
    entries = entries.fillna(False)

    n = len(df)
    idx_entradas = np.flatnonzero(entries.to_numpy())
    salida = np.zeros(n, dtype=bool)
    for i in idx_entradas:
        j = i + hold_bars
        if j < n:
            salida[j] = True

    exits = pd.Series(salida, index=df.index)

    return entries, exits