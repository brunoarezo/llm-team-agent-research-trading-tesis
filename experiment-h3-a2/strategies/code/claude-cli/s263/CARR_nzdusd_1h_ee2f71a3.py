import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "atr_pct_max": (0.3, 0.9, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, ma_n, atr_n, atr_pct_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_rank = atr.rolling(100, min_periods=100).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    hora = df.index.hour
    en_ventana = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["atr_rank"] = atr_rank
    out["en_ventana"] = en_ventana.astype(float)
    out["close_sobre_ma"] = (close > ma).astype(float)
    return out


def generate_signals(df, hora_entrada, ma_n, atr_n, atr_pct_max, hold_bars):
    ind = indicators(df, hora_entrada, ma_n, atr_n, atr_pct_max, hold_bars)
    close = df["close"]

    tendencia_alcista = close > ind["ma"]
    rango_contenido = ind["atr_rank"] < atr_pct_max
    en_ventana = ind["en_ventana"] > 0.5

    entries = (en_ventana & tendencia_alcista & rango_contenido).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    below_ma = (close < ind["ma"]).fillna(False).to_numpy()

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida = limite
        for j in range(i + 1, limite + 1):
            if below_ma[j]:
                salida = j
                break
        exits.iloc[salida] = True

    entries = entries & (~exits)
    return entries, exits