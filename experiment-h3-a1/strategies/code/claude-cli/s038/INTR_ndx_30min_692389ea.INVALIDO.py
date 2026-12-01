import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 80, "int"),       # dias de lookback para las estadisticas de la barra de apertura (centro ~40)
    "k": (0.2, 2.0, "float"),   # multiplicador de desviacion tipica sobre el retorno de apertura (centro ~0.8)
    "s": (0.5, 3.0, "float"),   # multiplicador del ATR de 30min para el stop (centro ~1.5)
    "atr_period": (5, 30, "int"),  # barras de 30min para el ATR (centro ~13, ~1 sesion)
}

_OPEN_TIME = pd.Timestamp("14:30").time()
_CLOSE_TIME = pd.Timestamp("21:30").time()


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


def _daily_opening_thresholds(df, N, k):
    """Calcula, para cada dia, el umbral de retorno y de volumen de la barra
    de apertura usando SOLO los N dias anteriores (excluyendo el dia actual)."""
    opening_mask = df.index.time == _OPEN_TIME
    dates = pd.Index(df.index.date)

    op_close = df["close"].where(opening_mask)
    op_open = df["open"].where(opening_mask)
    op_vol = df["volume"].where(opening_mask)

    op_ret_bar = op_close / op_open - 1.0

    daily_ret = pd.Series(op_ret_bar.values, index=dates).dropna()
    daily_vol = pd.Series(op_vol.values, index=dates).dropna()
    daily_ret = daily_ret[~daily_ret.index.duplicated(keep="first")].sort_index()
    daily_vol = daily_vol[~daily_vol.index.duplicated(keep="first")].sort_index()

    # shift(1) antes del rolling: el umbral del dia d usa solo dias d-N .. d-1
    roll_std_prev = daily_ret.shift(1).rolling(N, min_periods=N).std()
    roll_med_vol_prev = daily_vol.shift(1).rolling(N, min_periods=N).median()

    ret_threshold_daily = -k * roll_std_prev
    vol_threshold_daily = roll_med_vol_prev

    day_series = pd.Series(dates, index=df.index)
    return_threshold = day_series.map(ret_threshold_daily)
    volume_threshold = day_series.map(vol_threshold_daily)

    return return_threshold, volume_threshold


def indicators(df, N, k, s, atr_period):
    bar_return = df["close"] / df["open"] - 1.0

    return_threshold, volume_threshold = _daily_opening_thresholds(df, N, k)

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    stop_distance = s * atr

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "return_threshold": return_threshold,
            "volume_threshold": volume_threshold,
            "atr": atr,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k, s, atr_period):
    ind = indicators(df, N, k, s, atr_period)

    times = df.index.time
    is_opening = times == _OPEN_TIME
    is_closing = times == _CLOSE_TIME

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    bar_return = ind["bar_return"].to_numpy()
    return_threshold = ind["return_threshold"].to_numpy()
    volume_threshold = ind["volume_threshold"].to_numpy()
    stop_distance = ind["stop_distance"].to_numpy()

    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    vols = df["volume"].to_numpy()

    in_position = False
    stop_level = -np.inf

    idx = df.index
    n = len(idx)

    for i in range(n):
        if in_position:
            if lows[i] <= stop_level:
                exits.iloc[i] = True
                in_position = False
                continue
            if is_closing[i]:
                exits.iloc[i] = True
                in_position = False
                continue
        else:
            if is_opening[i]:
                rt = return_threshold[i]
                vt = volume_threshold[i]
                sd = stop_distance[i]
                if (
                    not np.isnan(rt)
                    and not np.isnan(vt)
                    and not np.isnan(sd)
                    and bar_return[i] < rt
                    and vols[i] > vt
                ):
                    entries.iloc[i] = True
                    in_position = True
                    stop_level = closes[i] - sd

    return entries, exits