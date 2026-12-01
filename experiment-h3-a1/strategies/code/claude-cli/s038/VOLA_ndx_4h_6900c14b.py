import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rv": (15, 45, "int"),
    "n_pct": (250, 750, "int"),
    "q_entrada": (15.0, 45.0, "float"),
    "q_salida": (45.0, 75.0, "float"),
    "m_salto": (2.0, 4.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rolling_percentile(series, window):
    def _pct_rank(x):
        last = x[-1]
        return (x < last).sum() / len(x) * 100.0

    return series.rolling(window=window, min_periods=window).apply(_pct_rank, raw=True)


def indicators(df, n_rv, n_pct, q_entrada, q_salida, m_salto):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rv = log_ret.rolling(window=n_rv, min_periods=n_rv).std()
    rv_pct = _rolling_percentile(rv, n_pct)

    tr = _true_range(df)
    tr_mean = tr.rolling(window=n_rv, min_periods=n_rv).mean()
    tr_ratio = tr / tr_mean

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = rv
    out["rv_percentile"] = rv_pct
    out["true_range"] = tr
    out["tr_mean"] = tr_mean
    out["tr_ratio"] = tr_ratio
    return out


def generate_signals(df, n_rv, n_pct, q_entrada, q_salida, m_salto):
    ind = indicators(df, n_rv, n_pct, q_entrada, q_salida, m_salto)

    rv_pct = ind["rv_percentile"]
    tr_ratio = ind["tr_ratio"]

    valid = rv_pct.notna() & tr_ratio.notna()

    entries = valid & (rv_pct < q_entrada)
    exits = (valid & (rv_pct > q_salida)) | (tr_ratio > m_salto)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits