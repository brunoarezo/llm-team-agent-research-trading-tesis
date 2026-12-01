import numpy as np
import pandas as pd

PARAM_SPACE = {
    "sma_long": (50, 300, "int"),
    "pos_max": (0.2, 0.8, "float"),
    "hold_bars": (1, 10, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}

ATR_N = 14  # fijo, no es parametro libre


def indicators(df, sma_long, pos_max, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_long, min_periods=sma_long).mean()

    rng = (high - low).replace(0.0, np.nan)
    pos_in_range = (close - low) / rng

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_N, min_periods=ATR_N).mean()

    # Deteccion causal de apertura/cierre de sesion local, sin usar barras
    # futuras: comparamos cada barra solo con la barra ANTERIOR (shift(1)).
    idx = df.index.to_series()
    date = idx.dt.normalize()
    new_day = (date != date.shift(1)).astype(int)  # 1 = primera barra de la sesion (reapertura)

    prev_hour = idx.shift(1).dt.hour
    # cuando empieza un dia nuevo, la hora de la barra ANTERIOR fue el cierre
    # de la sesion previa; propagamos ese dato hacia adelante (ffill) como
    # mejor estimacion causal de la hora de cierre habitual.
    close_hour_obs = prev_hour.where(new_day.astype(bool))
    known_close_hour = close_hour_obs.ffill()
    is_session_close = ((idx.dt.hour == known_close_hour) & known_close_hour.notna()).astype(int)

    out = pd.DataFrame(
        {
            "sma_long": sma,
            "pos_in_range": pos_in_range,
            "atr": atr,
            "is_session_open": new_day,
            "is_session_close": is_session_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_long, pos_max, hold_bars, stop_atr):
    ind = indicators(df, sma_long, pos_max, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_open = ind["is_session_open"].to_numpy().astype(bool)
    is_close_bar = ind["is_session_close"].to_numpy().astype(bool)
    sma = ind["sma_long"].to_numpy()
    pos_in_range = ind["pos_in_range"].to_numpy()
    atr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()

    entry_candidate = (
        is_close_bar
        & ~np.isnan(sma)
        & (close_arr > sma)
        & ~np.isnan(pos_in_range)
        & (pos_in_range < pos_max)
        & ~np.isnan(atr)
    )

    in_position = False
    stop_level = np.nan
    reopen_seen = False
    exit_target_idx = -1

    for i in range(n):
        if in_position:
            if not reopen_seen and is_open[i]:
                reopen_seen = True
                exit_target_idx = i + hold_bars - 1

            stop_hit = close_arr[i] <= stop_level
            timed_exit = reopen_seen and i >= exit_target_idx

            if stop_hit or timed_exit:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan
                reopen_seen = False
                exit_target_idx = -1
            continue

        if entry_candidate[i]:
            entries.iloc[i] = True
            in_position = True
            stop_level = close_arr[i] - stop_atr * atr[i]
            reopen_seen = False
            exit_target_idx = -1

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits