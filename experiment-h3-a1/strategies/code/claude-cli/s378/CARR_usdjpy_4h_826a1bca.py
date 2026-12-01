import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (5, 30, "int"),
    "vol_ref": (40, 150, "float"),
    "ma_win": (10, 80, "int"),
    "vol_entry_pct": (0.35, 0.65, "float"),
    "vol_exit_pct": (0.75, 0.97, "float"),
}


def _realized_vol(close, vol_win):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(vol_win, min_periods=vol_win).std()


def _rolling_rank(series, window):
    # Rango percentil del último valor dentro de su propia ventana histórica,
    # usando solo datos hasta la barra actual (sin mirar al futuro).
    window = int(window)

    def _rank_last(x):
        last = x[-1]
        return (x <= last).sum() / len(x)

    return series.rolling(window, min_periods=window).apply(_rank_last, raw=True)


def indicators(df, vol_win, vol_ref, ma_win, vol_entry_pct, vol_exit_pct):
    vol_win = int(vol_win)
    ma_win = int(ma_win)
    vol_ref_int = int(vol_ref)

    close = df["close"]

    realized_vol = _realized_vol(close, vol_win)
    vol_rank = _rolling_rank(realized_vol, vol_ref_int)
    ma = close.rolling(ma_win, min_periods=ma_win).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    return out


def generate_signals(df, vol_win, vol_ref, ma_win, vol_entry_pct, vol_exit_pct):
    ind = indicators(df, vol_win, vol_ref, ma_win, vol_entry_pct, vol_exit_pct)
    close = df["close"]

    vol_rank = ind["vol_rank"]
    ma = ind["ma"]

    valid = vol_rank.notna() & ma.notna()

    entries = valid & (vol_rank < vol_entry_pct) & (close > ma)
    exits = valid & ((vol_rank > vol_exit_pct) | (close < ma))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits