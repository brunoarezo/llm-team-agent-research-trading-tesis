import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ventana_pct": (50, 300, "int"),
    "pct_comp": (5.0, 40.0, "float"),
    "donchian_n": (5, 50, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    r1 = df["high"] - df["low"]
    r2 = (df["high"] - prev_close).abs()
    r3 = (df["low"] - prev_close).abs()
    tr = pd.concat([r1, r2, r3], axis=1).max(axis=1)
    return tr


def _rolling_percentile(series, window):
    # Percentil (0-1) del valor actual dentro de su propia ventana trailing,
    # usando solo datos hasta la barra actual (sin fuga de futuro).
    min_p = max(2, window // 2)

    def _pct(x):
        return (x <= x[-1]).mean()

    return series.rolling(window=window, min_periods=min_p).apply(_pct, raw=True)


def indicators(df, atr_n, ventana_pct, pct_comp, donchian_n):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    atr_pctile = _rolling_percentile(atr, ventana_pct)

    # Canal de Donchian construido solo con barras previas ya cerradas
    # (shift(1) antes del rolling excluye la barra actual).
    donchian_upper = df["high"].shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    donchian_lower = df["low"].shift(1).rolling(window=donchian_n, min_periods=donchian_n).min()

    umbral_comp = pct_comp / 100.0
    compression = (atr_pctile < umbral_comp).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_pctile"] = atr_pctile
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["compression"] = compression
    return out


def generate_signals(df, atr_n, ventana_pct, pct_comp, donchian_n):
    ind = indicators(df, atr_n, ventana_pct, pct_comp, donchian_n)

    compression_bool = ind["compression"] > 0.5
    compression_prev = compression_bool.shift(1).fillna(False)

    breakout_up = df["close"] > ind["donchian_upper"]
    breakout_down = df["close"] < ind["donchian_lower"]

    entries = (compression_prev & breakout_up).fillna(False)

    # Precio de la última entrada conocida hasta la barra actual (sin fuga futura:
    # solo propaga hacia adelante valores ya observados).
    entry_price = df["close"].where(entries).ffill()

    atr_pctile_alto = ind["atr_pctile"] > 0.80
    expansion_agotada = (atr_pctile_alto & (df["close"] < entry_price)).fillna(False)

    exits = (breakout_down | expansion_agotada).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits