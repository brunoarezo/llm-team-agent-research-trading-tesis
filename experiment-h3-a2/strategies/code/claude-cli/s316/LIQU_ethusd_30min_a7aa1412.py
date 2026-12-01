import pandas as pd
import numpy as np

PARAM_SPACE = {
    "seq": (2, 6, "int"),
    "base_n": (20, 80, "int"),
    "act_mult": (1.2, 3.0, "float"),
    "drop_atr": (0.3, 2.5, "float"),
    "hold": (2, 12, "int"),
}


def indicators(df, seq, base_n, act_mult, drop_atr, hold):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    is_down = (close < open_).astype(int)

    # racha consecutiva de barras bajistas terminando en la barra actual
    grp = (is_down == 0).cumsum()
    down_streak = is_down.groupby(grp).cumsum()

    # base de actividad: mediana de volumen en las base_n barras previas (excluye la actual)
    base_act = volume.shift(1).rolling(base_n, min_periods=base_n).median()

    # media de actividad en las últimas seq barras (incluida la actual)
    act_mean_seq = volume.rolling(seq, min_periods=seq).mean()

    # retorno acumulado de las últimas seq barras
    close_seq_ago = close.shift(seq)
    cum_ret = (close - close_seq_ago) / close_seq_ago

    # ATR(14) en términos porcentuales, usando datos hasta t-1 para no mirar el futuro en el rango de hoy
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_pct = atr / prev_close

    act_ratio = act_mean_seq / base_act
    drop_threshold = -drop_atr * atr_pct

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["base_act"] = base_act
    out["act_mean_seq"] = act_mean_seq
    out["act_ratio"] = act_ratio
    out["cum_ret"] = cum_ret
    out["atr_pct"] = atr_pct
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, seq, base_n, act_mult, drop_atr, hold):
    ind = indicators(df, seq, base_n, act_mult, drop_atr, hold)

    cond_streak = ind["down_streak"] >= seq
    cond_act = ind["act_ratio"] > act_mult
    cond_drop = ind["cum_ret"] < ind["drop_threshold"]

    entries = (cond_streak & cond_act & cond_drop).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"].values
    entry_idx = np.where(entries.values)[0]

    for i in entry_idx:
        entry_high = high[i]
        exit_i = min(i + hold, n - 1)
        # revisar si el máximo supera el máximo de la barra de entrada antes del límite de tiempo
        early_exit_i = None
        for j in range(i + 1, exit_i + 1):
            if high[j] > entry_high:
                early_exit_i = j
                break
        target_i = early_exit_i if early_exit_i is not None else exit_i
        exits.iloc[target_i] = True

    return entries, exits