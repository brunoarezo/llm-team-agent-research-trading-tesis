import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (10, 40, "int"),
    "trigger_win": (2, 10, "int"),
    "k_move": (0.5, 3.0, "float"),
    "spike_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, act_n, trigger_win, k_move, spike_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    vol_mean = volume.rolling(act_n, min_periods=act_n).mean()
    ret_std = ret.rolling(act_n, min_periods=act_n).std()

    # Barra candidata a fase 1: caída fuerte + explosión de tics (volume)
    move_thresh = -k_move * ret_std
    is_drop = ret < move_thresh
    is_spike = volume > (spike_mult * vol_mean)
    phase1_bar = (is_drop & is_spike).astype(float)

    # Existe alguna barra de fase 1 dentro de las últimas trigger_win barras
    # cerradas ANTERIORES a la actual (excluye la barra en curso de evaluación).
    phase1_prev = phase1_bar.shift(1)
    phase1_recent = phase1_prev.rolling(trigger_win, min_periods=1).max()

    # Nivel de referencia de la barra de fase 1 más reciente dentro de la ventana:
    # usamos el high y low de la barra marcada como fase1, propagados hacia
    # adelante mientras siga vigente dentro de la ventana de trigger.
    phase1_high = high.where(phase1_bar == 1)
    phase1_low = low.where(phase1_bar == 1)
    # Propagar el último valor de fase1 visto (solo pasado, sin bfill)
    ref_high = phase1_high.shift(1).ffill()
    ref_low = phase1_low.shift(1).ffill()

    # Fase 2: actividad agotada (volume por debajo de su media) y vela alcista
    exhausted = volume < vol_mean
    bullish = close >= open_
    phase2_bar = (exhausted & bullish).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_mean"] = vol_mean
    out["ret_std"] = ret_std
    out["is_drop"] = is_drop.astype(float)
    out["is_spike"] = is_spike.astype(float)
    out["phase1_bar"] = phase1_bar
    out["phase1_recent"] = phase1_recent
    out["ref_high"] = ref_high
    out["ref_low"] = ref_low
    out["phase2_bar"] = phase2_bar
    return out


def generate_signals(df, act_n, trigger_win, k_move, spike_mult, hold_bars):
    ind = indicators(df, act_n, trigger_win, k_move, spike_mult, hold_bars)
    close = df["close"]

    entries = (ind["phase1_recent"] == 1) & (ind["phase2_bar"] == 1)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    ref_high_arr = ind["ref_high"].to_numpy()
    ref_low_arr = ind["ref_low"].to_numpy()

    for i in entry_idx:
        target = ref_high_arr[i]
        stop = ref_low_arr[i]
        max_i = min(i + hold_bars, n - 1)
        exit_i = max_i
        for j in range(i + 1, max_i + 1):
            c = close_arr[j]
            hit_target = (not np.isnan(target)) and c >= target
            hit_stop = (not np.isnan(stop)) and c < stop
            if hit_target or hit_stop:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits