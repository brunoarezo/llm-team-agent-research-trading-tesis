import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (3, 10, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_ratio": (0.3, 1.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_seq, k_atr, atr_n, vol_ratio, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # --- True Range / ATR (solo usa la barra actual y el cierre anterior) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # --- Racha de barras bajistas consecutivas terminando en la barra actual ---
    is_down = close < open_
    reset_grp = (~is_down).cumsum()
    streak = is_down.groupby(reset_grp).cumcount() + 1
    streak = streak.where(is_down, 0).astype(float)

    # --- Profundidad de la caída: desde el máximo de las últimas n_seq barras hasta el cierre actual ---
    seq_high = high.rolling(n_seq).max()
    decline = seq_high - close

    # --- Volumen de tics: media reciente (n_seq barras) vs media de las 20 barras previas a la secuencia ---
    vol_recent = volume.rolling(n_seq).mean()
    vol_prior = volume.shift(n_seq).rolling(20).mean()
    vol_ma20 = volume.rolling(20).mean()

    cond_seq = streak >= n_seq
    cond_depth = decline > (k_atr * atr)
    cond_vol_dry = vol_recent < (vol_ratio * vol_prior)
    cond_last_down = close < open_

    raw_entry = cond_seq & cond_depth & cond_vol_dry & cond_last_down
    raw_entry = raw_entry.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["streak"] = streak
    out["seq_high"] = seq_high
    out["decline"] = decline
    out["vol_recent"] = vol_recent
    out["vol_prior"] = vol_prior
    out["vol_ma20"] = vol_ma20
    out["raw_entry"] = raw_entry.astype(int)
    return out


def generate_signals(df, n_seq, k_atr, atr_n, vol_ratio, hold_bars):
    ind = indicators(df, n_seq, k_atr, atr_n, vol_ratio, hold_bars)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    volume = df["volume"].to_numpy()

    raw_entry = ind["raw_entry"].to_numpy().astype(bool)
    seq_high = ind["seq_high"].to_numpy()
    vol_ma20 = ind["vol_ma20"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                entry_low = low[i]
                sh = seq_high[i]
                if np.isnan(sh):
                    sh = entry_low
                target_price = entry_low + 0.5 * (sh - entry_low)
        else:
            bars_in_trade += 1
            cond_target = close[i] >= target_price
            vma = vol_ma20[i]
            cond_vol_return = (not np.isnan(vma)) and (volume[i] > vma)
            cond_hold = bars_in_trade >= hold_bars

            if cond_target or cond_vol_return or cond_hold:
                exits[i] = True
                in_position = False
                target_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits