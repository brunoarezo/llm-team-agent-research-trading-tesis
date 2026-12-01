import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r_min": (1.0, 4.0, "float"),
    "hold_max": (2, 12, "int"),
}

_WINDOW = 20          # ventana fija de medianas por hora del bróker
_FLOOR_MULT = 0.6      # piso fijo de recorrido
_RETREAT_MULT = 1.5    # factor fijo de retirada del absorbedor


def _true_range(df):
    prev_close = df["close"].shift(1)
    hi = pd.concat([df["high"], prev_close], axis=1).max(axis=1)
    lo = pd.concat([df["low"], prev_close], axis=1).min(axis=1)
    return hi - lo


def indicators(df, r_min, hold_max):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    hour = pd.Series(df.index.hour, index=df.index)

    # mediana de volumen y de rango verdadero de las 20 barras PREVIAS
    # de la misma hora del bróker (shift(1) excluye la barra actual).
    mv = volume.groupby(hour).transform(
        lambda s: s.rolling(_WINDOW, min_periods=_WINDOW).median().shift(1)
    )
    mr = tr.groupby(hour).transform(
        lambda s: s.rolling(_WINDOW, min_periods=_WINDOW).median().shift(1)
    )

    vol_norm = volume / mv
    tr_norm = tr / mr

    denom = mv * tr
    with np.errstate(divide="ignore", invalid="ignore"):
        r_abs = np.where(denom > 0, (volume * mr) / denom, np.nan)
    r_abs = pd.Series(r_abs, index=df.index)

    tr_floor = _FLOOR_MULT * mr
    retreat_threshold = _RETREAT_MULT * mr
    operable = hour != 0

    out = pd.DataFrame(
        {
            "hour": hour,
            "true_range": tr,
            "median_volume": mv,
            "median_true_range": mr,
            "vol_norm": vol_norm,
            "tr_norm": tr_norm,
            "r_abs": r_abs,
            "tr_floor": tr_floor,
            "retreat_threshold": retreat_threshold,
            "operable": operable,
            "close_gt_open": close > open_,
        },
        index=df.index,
    )
    return out


def generate_signals(df, r_min, hold_max):
    ind = indicators(df, r_min, hold_max)

    n = len(df)
    open_ = df["open"].values
    close = df["close"].values

    tr = ind["true_range"].values
    mr = ind["median_true_range"].values
    r_abs = ind["r_abs"].values
    tr_floor = ind["tr_floor"].values
    retreat_threshold = ind["retreat_threshold"].values
    operable = ind["operable"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if operable[i] and not np.isnan(mr[i]) and not np.isnan(r_abs[i]):
                cond_dir = close[i] > open_[i]
                cond_floor = tr[i] >= tr_floor[i]
                cond_r = r_abs[i] >= r_min
                if cond_dir and cond_floor and cond_r:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
        else:
            if operable[i]:
                bars_elapsed = i - entry_idx
                cond_time = bars_elapsed >= hold_max
                cond_retreat = (
                    not np.isnan(mr[i])
                    and close[i] < open_[i]
                    and tr[i] > retreat_threshold[i]
                )
                if cond_time or cond_retreat:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits