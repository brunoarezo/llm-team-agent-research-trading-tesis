import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (5, 20, "int"),
    "atr_slow": (30, 80, "int"),
    "comp_ratio": (0.5, 0.95, "float"),
    "persist_n": (2, 12, "int"),
    "regime_ma": (20, 100, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def indicators(df, atr_fast, atr_slow, comp_ratio, persist_n, regime_ma):
    atr_f = _atr(df, atr_fast)
    atr_s = _atr(df, atr_slow)
    ratio = atr_f / atr_s.replace(0, np.nan)

    compressed = ratio < comp_ratio
    persist_count = compressed.rolling(persist_n, min_periods=persist_n).sum()
    sustained_compression = persist_count >= persist_n

    regime_avg = df["close"].rolling(regime_ma, min_periods=regime_ma).mean()
    drift_ok = df["close"] > regime_avg

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_f
    out["atr_slow"] = atr_s
    out["ratio"] = ratio
    out["sustained_compression"] = sustained_compression.astype(float)
    out["regime_avg"] = regime_avg
    out["drift_ok"] = drift_ok.astype(float)
    return out


def generate_signals(df, atr_fast, atr_slow, comp_ratio, persist_n, regime_ma):
    ind = indicators(df, atr_fast, atr_slow, comp_ratio, persist_n, regime_ma)

    entry_condition = (ind["sustained_compression"] > 0) & (ind["drift_ok"] > 0)
    # Entrada en la apertura de la barra siguiente: la señal se marca en la
    # barra actual pero, al aplicarse en la apertura de la barra siguiente,
    # se desplaza una posición hacia adelante para no usar la barra propia
    # antes de que cierre (evita look-ahead: shift(1), nunca shift(-1)).
    entries = entry_condition.shift(1).fillna(False).astype(bool)

    exit_condition = ind["ratio"] > 1.0
    exits = exit_condition.shift(1).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits