import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "cc": (0.18, 0.62, "float"),
    "stop_atr": (3.0, 5.0, "float"),
}

_N_FAST = 5
_N_SLOW = 60
_Q_WINDOW = 250
_BAND_HALF = 0.13
_DD_LOOKBACK = 30
_DD_THRESH = -0.018
_PART_LOOKBACK = 60
_PART_MAX = 1.20
_ATR_STOP_PERIOD = 14
_HOLD_BARS = 24  # 4 dias habiles * 6 barras de 4h


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def _wilder_atr(tr, period):
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def indicators(df, cc, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    tr = _true_range(df)

    atr_fast = _wilder_atr(tr, _N_FAST)
    atr_slow = _wilder_atr(tr, _N_SLOW)
    atr_stop = _wilder_atr(tr, _ATR_STOP_PERIOD)

    cr = atr_fast / atr_slow

    # percentil rolling de cr dentro de sus ultimos 250 valores (sin mirar al futuro)
    def _rolling_rank_pct(s, window):
        n = len(s)
        out = np.full(n, np.nan)
        vals = s.values
        for i in range(n):
            if i + 1 < window:
                continue
            start = i + 1 - window
            win = vals[start:i + 1]
            if np.isnan(win).any():
                continue
            current = win[-1]
            rank = (win <= current).sum()
            out[i] = (rank - 1) / (len(win) - 1) if len(win) > 1 else 0.5
        return pd.Series(out, index=s.index)

    q = _rolling_rank_pct(cr, _Q_WINDOW)

    # drawdown contra el maximo de high de las ultimas 30 barras incluida la actual
    roll_max_high = high.rolling(_DD_LOOKBACK, min_periods=_DD_LOOKBACK).max()
    dd = close / roll_max_high - 1.0

    # hora del broker
    hour = pd.Series(df.index.hour, index=df.index)

    # participacion normalizada por hora: mediana de volumen de la misma hora, ultimas 60 fechas (barras) de esa hora
    def _rolling_median_same_hour(vol, hours, window):
        n = len(vol)
        out = np.full(n, np.nan)
        vol_vals = vol.values
        hour_vals = hours.values
        # agrupar indices por hora y mantener listas crecientes
        buckets = {}
        idx_in_bucket = {}
        for i in range(n):
            h = hour_vals[i]
            if h not in buckets:
                buckets[h] = []
            bucket = buckets[h]
            if len(bucket) >= 1:
                # mediana de hasta 'window' valores anteriores de esa misma hora (sin incluir actual)
                sample = bucket[-window:]
                out[i] = np.median(sample)
            bucket.append(vol_vals[i])
        return pd.Series(out, index=vol.index)

    median_same_hour = _rolling_median_same_hour(volume, hour, _PART_LOOKBACK)
    participation = volume / median_same_hour

    result = pd.DataFrame({
        "cr": cr,
        "q": q,
        "dd": dd,
        "participation": participation,
        "atr_stop": atr_stop,
        "hour": hour,
    }, index=df.index)

    return result


def generate_signals(df, cc, stop_atr):
    ind = indicators(df, cc, stop_atr)

    dd = ind["dd"]
    q = ind["q"]
    participation = ind["participation"]
    hour = ind["hour"]
    atr_stop = ind["atr_stop"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_dd = dd <= _DD_THRESH
    cond_band = (q >= (cc - _BAND_HALF)) & (q <= (cc + _BAND_HALF))
    cond_part = participation <= _PART_MAX

    signal_raw = cond_dd & cond_band & cond_part & dd.notna() & q.notna() & participation.notna()

    open_arr = df["open"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    hour_arr = hour.values
    atr_stop_arr = atr_stop.values
    signal_arr = signal_raw.values

    operable_hours = {4, 8, 12, 16, 20}

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            # evaluar si en la barra i-1 (ya cerrada) hubo senal, para entrar en i
            if i > 0 and signal_arr[i - 1]:
                # candidato: entrar en open de barra i, salvo que i sea 00:00
                if hour_arr[i] == 0:
                    pass  # se descarta, no se posterga
                else:
                    entries_arr[i] = True
                    in_position = True
                    entry_idx = i
                    bars_held = 0
                    stop_level = open_arr[i] - stop_atr * atr_stop_arr[i - 1]
            i += 1
            continue

        # en posicion: evaluar salida en la barra actual (si es operable)
        if in_position:
            bars_held = i - entry_idx
            is_operable = hour_arr[i] in operable_hours

            if is_operable:
                hit_stop = low_arr[i] <= stop_level
                calendar_due = bars_held >= _HOLD_BARS
                if hit_stop or calendar_due:
                    exits_arr[i] = True
                    in_position = False
                    entry_idx = -1
                    stop_level = np.nan
                    i += 1
                    continue
            i += 1
            continue

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits