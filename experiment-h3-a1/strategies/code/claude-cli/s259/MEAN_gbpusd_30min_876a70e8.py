import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "vol_ratio": (0.5, 1.1, "float"),
    "lookback": (10, 40, "int"),
    "drop_atr": (0.3, 2.0, "float"),
    "hold_max": (5, 25, "int"),
}


def indicators(df, n_down, vol_ratio, lookback, drop_atr, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # --- True Range / ATR (causal, solo pasado) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(lookback, min_periods=lookback).mean()

    # --- racha de barras bajistas consecutivas (causal) ---
    is_down = (close < open_)
    reset_group = (~is_down).cumsum()
    down_streak = is_down.astype(int).groupby(reset_group).cumcount() + 1
    down_streak = down_streak.where(is_down, 0)

    # --- actividad de tics: media de la secuencia vs media histórica ---
    vol_seq_avg = volume.rolling(n_down, min_periods=n_down).mean()
    vol_lookback_avg = volume.rolling(lookback, min_periods=lookback).mean()
    vol_threshold = vol_ratio * vol_lookback_avg

    # --- dislocación acumulada desde el close previo a la secuencia ---
    close_prior = close.shift(n_down)
    drop = close_prior - close
    drop_threshold = drop_atr * atr

    # --- posición del close dentro del rango de la barra ---
    close_vs_low = close - low

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["atr"] = atr
    out["vol_seq_avg"] = vol_seq_avg
    out["vol_lookback_avg"] = vol_lookback_avg
    out["vol_threshold"] = vol_threshold
    out["close_prior"] = close_prior
    out["drop"] = drop
    out["drop_threshold"] = drop_threshold
    out["close_vs_low"] = close_vs_low
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, n_down, vol_ratio, lookback, drop_atr, hold_max):
    ind = indicators(df, n_down, vol_ratio, lookback, drop_atr, hold_max)
    close = df["close"]
    low = df["low"]

    # (1) secuencia de al menos n_down cierres bajistas consecutivos
    cond_seq = ind["down_streak"] >= n_down

    # (2) actividad de tics contrayéndose frente a la media histórica
    cond_vol = ind["vol_seq_avg"] < ind["vol_threshold"]

    # (3) dislocación material medida en múltiplos de ATR
    cond_drop = ind["drop"] > ind["drop_threshold"]

    # (4) el cierre no está en el extremo absoluto de la barra
    cond_close_pos = ind["close_vs_low"] > 0

    entries = (cond_seq & cond_vol & cond_drop & cond_close_pos).fillna(False)
    entries = entries.astype(bool)

    # --- nivel objetivo de reversión: close previo a la secuencia que originó la entrada ---
    n = len(df)
    idx_pos = np.arange(n)

    entry_target = ind["close_prior"].where(entries)
    entry_target = entry_target.ffill()

    entry_bar_idx = pd.Series(np.where(entries.values, idx_pos, np.nan), index=df.index)
    entry_bar_idx = entry_bar_idx.ffill()
    bars_since_entry = idx_pos - entry_bar_idx.values

    reversal_exit = (close > entry_target).fillna(False)
    time_exit = pd.Series(bars_since_entry >= hold_max, index=df.index).fillna(False)
    # bars_since_entry es NaN (-> False por comparación) mientras no ha habido ninguna entrada
    time_exit = time_exit & entry_bar_idx.notna()

    exits = (reversal_exit | time_exit)
    exits = (exits & ~entries).astype(bool)

    return entries, exits