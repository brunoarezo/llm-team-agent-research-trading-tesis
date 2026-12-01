import pandas as pd
import numpy as np


PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "beta_mult": (0.5, 3.0, "float"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (2, 48, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, atr_n, k_atr, beta_mult, trend_n, hold_bars):
    close_a = df_a["close"]
    ret_a = close_a.pct_change()
    ret_b = df_b["close"].pct_change().reindex(df_a.index)

    atr_a = _atr(df_a, atr_n)
    price_change_a = close_a.diff()
    trend_ma_a = close_a.rolling(window=trend_n, min_periods=trend_n).mean()

    drop_threshold = -k_atr * atr_a
    beta_threshold = beta_mult * ret_b
    recovery_target = k_atr * 0.6 * atr_a

    cond_drop_atr = price_change_a < drop_threshold
    cond_disproportionate = ret_a < beta_threshold
    cond_trend = close_a > trend_ma_a

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["atr_a"] = atr_a
    out["price_change_a"] = price_change_a
    out["drop_threshold"] = drop_threshold
    out["beta_threshold"] = beta_threshold
    out["trend_ma_a"] = trend_ma_a
    out["recovery_target"] = recovery_target
    out["cond_drop_atr"] = cond_drop_atr.fillna(False)
    out["cond_disproportionate"] = cond_disproportionate.fillna(False)
    out["cond_trend"] = cond_trend.fillna(False)
    return out


def generate_signals(df_a, df_b, atr_n, k_atr, beta_mult, trend_n, hold_bars):
    ind = indicators(df_a, df_b, atr_n, k_atr, beta_mult, trend_n, hold_bars)
    close_a = df_a["close"]

    entries_long = (
        ind["cond_drop_atr"] & ind["cond_disproportionate"] & ind["cond_trend"]
    ).fillna(False)

    # Rastreo vectorizado del "episodio" de posición abierto por la última
    # señal de entrada: id de episodio, barras transcurridas desde la entrada
    # y precio de esa entrada, usando solo datos presentes y pasados.
    entry_id = entries_long.astype(int).cumsum()
    bars_since_entry = entry_id.groupby(entry_id).cumcount()
    in_episode = entry_id > 0
    last_entry_price = close_a.where(entries_long).ffill()

    recovery_target = ind["recovery_target"]
    recovered = (close_a - last_entry_price) >= recovery_target
    time_exit = bars_since_entry >= hold_bars

    exits_long = (in_episode & (time_exit | recovered)).fillna(False)
    # Exclusividad: una salida no puede coincidir con la barra de entrada.
    exits_long = exits_long & (~entries_long)

    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short