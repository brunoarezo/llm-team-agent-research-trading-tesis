import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (2, 12, "int"),
    "hold_bars": (3, 18, "int"),
    "tp_mult": (0.5, 4.0, "float"),
    "sl_mult": (1.5, 7.0, "float"),
}

_BROKER_HOURS = (4, 8, 12, 16, 20)
_ENTRY_HOURS = (4, 8, 12, 16)
_W_SCALE = 60


def _base_masks(df):
    hour = df.index.hour
    mask_broker = pd.Series(hour, index=df.index).isin(_BROKER_HOURS)
    mask_entry_hours = pd.Series(hour, index=df.index).isin(_ENTRY_HOURS)
    return mask_broker, mask_entry_hours


def indicators(df, n_days, hold_bars, tp_mult, sl_mult):
    mask_broker, mask_entry_hours = _base_masks(df)

    # nivel(t): maximo de los high de barras de horas de broker de las
    # n_days jornadas COMPLETAS inmediatamente anteriores a la jornada de t.
    day_key = df.index.normalize()
    daily_high = df["high"].where(mask_broker).groupby(day_key).max()
    level_by_day = daily_high.rolling(n_days, min_periods=n_days).max().shift(1)
    level = level_by_day.reindex(day_key)
    level.index = df.index

    # escala(t): media de (high-low)/close sobre las ultimas w_scale barras
    # de horas de broker, hasta t inclusive. w_scale=60 es constante fija.
    range_rel = ((df["high"] - df["low"]) / df["close"]).where(mask_broker)
    broker_idx = df.index[mask_broker]
    scale_on_broker = range_rel.loc[broker_idx].rolling(
        _W_SCALE, min_periods=_W_SCALE
    ).mean()
    scale = scale_on_broker.reindex(df.index)

    out = pd.DataFrame(
        {
            "level": level,
            "scale": scale,
            "mask_broker": mask_broker.astype(float),
            "mask_entry_hours": mask_entry_hours.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_days, hold_bars, tp_mult, sl_mult):
    ind = indicators(df, n_days, hold_bars, tp_mult, sl_mult)
    mask_broker = ind["mask_broker"].to_numpy().astype(bool)
    mask_entry_hours = ind["mask_entry_hours"].to_numpy().astype(bool)
    level = ind["level"].to_numpy()
    scale = ind["scale"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # posicion ordinal de cada barra de broker (horas 4,8,12,16,20)
    broker_pos = np.full(n, -1, dtype=np.int64)
    counter = -1
    for i in range(n):
        if mask_broker[i]:
            counter += 1
            broker_pos[i] = counter

    in_pos = False
    entry_target = 0.0
    entry_stop = 0.0
    entry_level_saved = 0.0
    entry_broker_pos = -1

    for i in range(n):
        if not in_pos:
            if mask_entry_hours[i]:
                lv = level[i]
                sc = scale[i]
                if (
                    not np.isnan(lv)
                    and not np.isnan(sc)
                    and sc > 0
                    and close[i] > lv
                ):
                    entries[i] = True
                    in_pos = True
                    entry_target = close[i] * (1.0 + tp_mult * sc)
                    entry_stop = close[i] * (1.0 - sl_mult * sc)
                    entry_level_saved = lv
                    entry_broker_pos = broker_pos[i]
            continue

        # hay posicion abierta: solo se evalua salida en horas 4,8,12,16
        if in_pos and mask_entry_hours[i]:
            c = close[i]
            bars_since = broker_pos[i] - entry_broker_pos
            hit_tp = c >= entry_target
            hit_sl = c <= entry_stop
            lost_level = c < entry_level_saved
            timed_out = bars_since >= hold_bars
            if hit_tp or hit_sl or lost_level or timed_out:
                exits[i] = True
                in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits