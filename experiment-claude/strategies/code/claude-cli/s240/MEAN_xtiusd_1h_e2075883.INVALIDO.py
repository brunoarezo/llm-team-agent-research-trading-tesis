import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (3, 8, "int"),
    "n_atr": (7, 25, "int"),
    "mult_atr": (0.5, 2.5, "float"),
    "frac_colapso": (0.3, 0.9, "float"),
    "hold_bars": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_seq, n_atr, mult_atr, frac_colapso, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    atr = _true_range(df).rolling(n_atr, min_periods=n_atr).mean()

    is_bear = (close < open_).astype(int)

    # longitud de la racha bajista terminando en la barra actual (sin mirar futuro)
    grp = (is_bear != is_bear.shift(1)).cumsum()
    bear_streak = is_bear.groupby(grp).cumsum() * is_bear

    # volumen creciente de forma monótona a lo largo de la racha:
    # cuenta cuántas barras consecutivas (dentro de la racha bajista) tienen
    # volumen mayor que la barra anterior
    vol_up = (volume > volume.shift(1)).astype(int)
    grp_vol = (vol_up != vol_up.shift(1)).cumsum()
    vol_up_streak = vol_up.groupby(grp_vol).cumsum() * vol_up

    seq_len = n_seq  # longitud requerida de la secuencia bajista

    # racha bajista de longitud >= n_seq terminando en la barra actual
    seq_ready = bear_streak >= seq_len

    # crecimiento monótono de volumen a lo largo de las últimas (n_seq - 1)
    # transiciones de la secuencia (n_seq barras -> n_seq-1 comparaciones)
    vol_monotonic = vol_up_streak >= (seq_len - 1)

    # retorno acumulado de la secuencia (close actual vs close previo al inicio)
    close_before_seq = close.shift(seq_len)
    seq_return = (close / close_before_seq) - 1.0

    cascade_magnitude = -mult_atr * (atr / close_before_seq.replace(0, np.nan))

    # volumen máximo dentro de la secuencia de n_seq barras que ya cerraron
    rolling_max_vol = volume.rolling(seq_len, min_periods=seq_len).max()

    # colapso de actividad en la barra actual respecto al máximo de la secuencia
    collapse_ratio = volume / rolling_max_vol.replace(0, np.nan)

    # máximo de la barra que inició la secuencia bajista (n_seq barras atrás)
    seq_start_high = df["high"].shift(seq_len - 1 + 1)  # placeholder, redefinido abajo

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bear_streak"] = bear_streak
    out["vol_up_streak"] = vol_up_streak
    out["seq_return"] = seq_return
    out["cascade_threshold"] = cascade_magnitude
    out["collapse_ratio"] = collapse_ratio
    out["seq_ready"] = seq_ready.astype(float)
    out["vol_monotonic"] = vol_monotonic.astype(float)
    return out


def generate_signals(df, n_seq, n_atr, mult_atr, frac_colapso, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, n_seq, n_atr, mult_atr, frac_colapso, hold_bars)

    seq_len = n_seq

    is_bear = (close < open_)
    seq_ready = ind["seq_ready"] > 0.5
    vol_monotonic = ind["vol_monotonic"] > 0.5

    seq_return = ind["seq_return"]
    cascade_threshold = ind["cascade_threshold"]
    magnitude_ok = seq_return < cascade_threshold

    collapse_ok = volume < (frac_colapso * volume.rolling(seq_len, min_periods=seq_len).max().shift(0))
    # nota: rolling_max_vol ya incluida en collapse_ratio; recomputamos umbral directo
    rolling_max_vol = volume.rolling(seq_len, min_periods=seq_len).max()
    collapse_ok = volume < (frac_colapso * rolling_max_vol)

    signal_bar = seq_ready & vol_monotonic & magnitude_ok & collapse_ok
    signal_bar = signal_bar.fillna(False)

    # entrada en apertura de t+1 -> se marca la entrada en la barra siguiente
    entries = signal_bar.shift(1).fillna(False)
    entries = entries & entries.notna()
    entries = pd.Series(entries.values, index=df.index).fillna(False)

    # nivel de referencia: máximo de la barra que inició la secuencia bajista
    # (n_seq barras antes de la barra de señal t)
    seq_start_high = high.shift(seq_len)
    seq_low_min = low.rolling(seq_len, min_periods=seq_len).min().shift(0)  # mínimo dentro de [t-n_seq, t-1]... ajustado abajo
    seq_low_min = low.shift(1).rolling(seq_len, min_periods=seq_len).min()

    atr = ind["atr"]

    target_level = pd.Series(np.nan, index=df.index)
    stop_level = pd.Series(np.nan, index=df.index)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    current_target = np.nan
    current_stop = np.nan

    entries_arr = entries.values
    close_arr = close.values
    target_arr = seq_start_high.values
    stop_arr = (seq_low_min - 0.5 * atr).values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = close_arr[i] > current_target if not np.isnan(current_target) else False
            hit_stop = close_arr[i] < current_stop if not np.isnan(current_stop) else False
            hit_time = bars_in_pos >= hold_bars
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                current_target = np.nan
                current_stop = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            current_target = target_arr[i]
            current_stop = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits