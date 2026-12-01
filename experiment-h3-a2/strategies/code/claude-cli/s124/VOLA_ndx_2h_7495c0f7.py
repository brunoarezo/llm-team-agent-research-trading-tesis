import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_pct": (250, 3000, "int"),   # ventana (en barras) para el percentil del rango normalizado
    "pct_bajo": (0.05, 0.35, "float"),   # percentil bajo -> dispara la entrada (contracción)
    "pct_alto": (0.55, 0.95, "float"),   # percentil alto -> dispara la salida (expansión)
    "ma_filtro": (20, 300, "int"),       # media móvil de tendencia que filtra la entrada
    "stop_atr": (1.0, 5.0, "float"),     # múltiplo de ATR(14) para el stop de protección
}

_SMOOTH_N = 3   # suavizado fijo del rango normalizado (no es un parámetro libre)
_ATR_N = 14     # ventana fija del ATR


def _pct_rank(x):
    # x es un array numpy de solo lectura entregado por rolling().apply(raw=True).
    # No se modifica in-place: solo se lee, evitando el error "read-only".
    last = x[-1]
    return np.mean(x <= last)


def indicators(df, ventana_pct, pct_bajo, pct_alto, ma_filtro, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_norm = (high - low) / close
    range_smooth = range_norm.rolling(window=_SMOOTH_N, min_periods=_SMOOTH_N).mean()

    pct_rank = range_smooth.rolling(
        window=ventana_pct, min_periods=ventana_pct
    ).apply(_pct_rank, raw=True)

    ma_trend = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_N, min_periods=_ATR_N).mean()

    out = pd.DataFrame(index=df.index)
    out["range_norm"] = range_norm
    out["range_smooth"] = range_smooth
    out["pct_rank"] = pct_rank
    out["ma_trend"] = ma_trend
    out["atr"] = atr
    return out


def generate_signals(df, ventana_pct, pct_bajo, pct_alto, ma_filtro, stop_atr):
    ind = indicators(df, ventana_pct, pct_bajo, pct_alto, ma_filtro, stop_atr)

    close = df["close"].to_numpy()
    pct_rank = ind["pct_rank"].to_numpy()
    ma_trend = ind["ma_trend"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)   # arrays propios, siempre escribibles
    exits = np.zeros(n, dtype=bool)

    contraction = pct_rank <= pct_bajo
    trend_ok = close > ma_trend
    entry_cond = contraction & trend_ok

    expansion_cond = pct_rank >= pct_alto

    in_position = False
    stop_price = -np.inf

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                in_position = True
                entry_price = close[i]
                atr_val = atr[i]
                if np.isnan(atr_val):
                    stop_price = -np.inf
                else:
                    stop_price = entry_price - stop_atr * atr_val
                entries[i] = True
        else:
            hit_stop = close[i] <= stop_price
            hit_expansion = expansion_cond[i]
            if hit_stop or hit_expansion:
                exits[i] = True
                in_position = False
                stop_price = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s