import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_win": (5, 30, "int"),
    "rank_win": (40, 250, "int"),
    "pct": (10.0, 40.0, "float"),
    "exit_pct": (50.0, 90.0, "float"),
    "ma_filtro": (20, 150, "int"),
}


def indicators(df, rv_win, rank_win, pct, exit_pct, ma_filtro):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(rv_win).std()

    rv_rank = rv.rolling(rank_win).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]) * 100.0,
        raw=False,
    )

    ma = close.rolling(ma_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_rank"] = rv_rank
    out["ma"] = ma
    out["pct_thr"] = pct
    out["exit_pct_thr"] = exit_pct
    return out


def generate_signals(df, rv_win, rank_win, pct, exit_pct, ma_filtro):
    ind = indicators(df, rv_win, rank_win, pct, exit_pct, ma_filtro)
    close = df["close"]

    rv_rank = ind["rv_rank"]
    ma = ind["ma"]

    comprimida = rv_rank < pct
    sobre_ma = close > ma

    entries = (comprimida & sobre_ma).fillna(False)

    expandida = rv_rank > exit_pct
    exits = expandida.fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits