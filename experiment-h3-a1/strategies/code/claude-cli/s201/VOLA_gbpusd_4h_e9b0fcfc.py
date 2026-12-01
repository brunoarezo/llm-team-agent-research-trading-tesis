import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (30, 150, "int"),
    "pct_low": (10.0, 35.0, "float"),
    "squeeze_n": (5, 30, "int"),
    "exp_mult": (1.1, 2.5, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _rolling_percentile_rank(series, lookback):
    # Percentil (0-100) del último valor de 'series' respecto a los
    # 'lookback' valores previos (excluyendo el actual), usando solo
    # información ya conocida en cada barra.
    def rank_last(window):
        if len(window) < 2 or np.isnan(window[-1]):
            return np.nan
        past = window[:-1]
        past = past[~np.isnan(past)]
        if len(past) == 0:
            return np.nan
        return 100.0 * (past < window[-1]).sum() / len(past)

    return series.rolling(lookback + 1, min_periods=lookback + 1).apply(
        rank_last, raw=True
    )


def indicators(df, atr_n, lookback, pct_low, squeeze_n, exp_mult):
    atr = _atr(df, atr_n)
    atr_pct_rank = _rolling_percentile_rank(atr, lookback)

    rng = df["high"] - df["low"]
    donchian_high = df["high"].rolling(squeeze_n, min_periods=squeeze_n).max()

    sma20 = df["close"].rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["range"] = rng
    out["range_over_atr"] = rng / atr
    out["donchian_high"] = donchian_high
    out["sma20"] = sma20
    out["was_squeezed"] = atr_pct_rank.shift(1) < pct_low
    out["expansion_exhausted"] = atr_pct_rank > 80.0
    return out


def generate_signals(df, atr_n, lookback, pct_low, squeeze_n, exp_mult):
    ind = indicators(df, atr_n, lookback, pct_low, squeeze_n, exp_mult)

    # Compresión detectada en la barra anterior (ya cerrada), evaluada
    # antes del posible movimiento de expansión de la barra actual.
    was_squeezed = ind["was_squeezed"].fillna(False)

    # Ruptura del máximo de las últimas squeeze_n barras (excluye la barra
    # actual porque rolling().max() sobre 'high' incluye la barra actual;
    # comparamos el cierre actual contra el máximo calculado hasta la
    # barra actual, que ya incorpora el propio high actual, así que usamos
    # el máximo desplazado una barra para no mirar al futuro del propio
    # nivel de ruptura).
    donchian_high_prev = df["high"].rolling(squeeze_n, min_periods=squeeze_n).max().shift(1)
    breakout = df["close"] > donchian_high_prev

    expansion_bar = ind["range_over_atr"] > exp_mult

    entries = (was_squeezed & breakout & expansion_bar).fillna(False)

    exit_below_sma = df["close"] < ind["sma20"]
    exit_expansion_gone = ind["expansion_exhausted"].fillna(False)

    exits = (exit_below_sma.fillna(False) | exit_expansion_gone).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits