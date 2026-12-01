import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "n_canal": (5, 30, "int"),
    "mult_caida": (0.5, 3.0, "float"),
    "mult_obj": (0.5, 3.0, "float"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_ma, n_atr, n_canal, mult_caida, mult_obj):
    close = df["close"]
    high = df["high"]
    open_ = df["open"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    atr = _atr(df, n_atr)
    canal_max = high.rolling(n_canal, min_periods=n_canal).max()

    # Retroceso desde el maximo reciente, medido en unidades de ATR (robusto a regimen).
    retroceso_atr = (canal_max - close) / atr

    tendencia_alcista = (close > ma).astype(float)
    vela_estabiliza = (close > open_).astype(float)
    umbral_retroceso = pd.Series(mult_caida, index=df.index)
    objetivo_hipotetico = close + mult_obj * atr

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["canal_max"] = canal_max
    out["retroceso_atr"] = retroceso_atr
    out["tendencia_alcista"] = tendencia_alcista
    out["vela_estabiliza"] = vela_estabiliza
    out["umbral_retroceso"] = umbral_retroceso
    out["objetivo_hipotetico"] = objetivo_hipotetico
    return out


def generate_signals(df, n_ma, n_atr, n_canal, mult_caida, mult_obj):
    ind = indicators(df, n_ma, n_atr, n_canal, mult_caida, mult_obj)

    close = df["close"].values
    open_ = df["open"].values
    atr = ind["atr"].values
    ma = ind["ma"].values
    retroceso = ind["retroceso_atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Tenencia maxima fija en barras: acorta la tenencia y eleva la frecuencia,
    # tal como pide la tesis. No es un parametro libre porque no se ajusta al
    # regimen, solo evita posiciones colgadas si nunca se alcanza el objetivo.
    hold_max = 15

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    entry_bar = -1

    for i in range(n):
        if np.isnan(atr[i]) or np.isnan(ma[i]) or np.isnan(retroceso[i]):
            continue

        if not in_position:
            is_uptrend = close[i] > ma[i]
            is_deep_pullback = retroceso[i] >= mult_caida
            is_stabilizing = close[i] > open_[i]

            if is_uptrend and is_deep_pullback and is_stabilizing:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                target_price = entry_price + mult_obj * atr[i]
                entry_bar = i
        else:
            reached_target = close[i] >= target_price
            timed_out = (i - entry_bar) >= hold_max

            if reached_target or timed_out:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                entry_bar = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s