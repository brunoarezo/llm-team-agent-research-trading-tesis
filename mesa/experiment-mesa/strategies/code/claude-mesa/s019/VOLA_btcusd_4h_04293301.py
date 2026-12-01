import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dose": (1.0, 2.0, "float"),
    "churn": (0.05, 0.30, "float"),
    "vent": (20, 150, "int"),
    "obj_bar": (0.5, 3.0, "float"),
    "hold": (3, 15, "int"),
}


def _operable_mask(df):
    # Barras cuya hora de reloj NO es 00:00
    return pd.Series(df.index.hour != 0, index=df.index)


def indicators(df, dose, churn, vent, obj_bar, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    operable = _operable_mask(df)

    range_valid = high > low
    range_pct = np.where(range_valid, (high - low) / close, np.nan)
    range_pct = pd.Series(range_pct, index=df.index)

    body_frac = np.where(range_valid, (close - open_).abs() / (high - low), np.nan)
    body_frac = pd.Series(body_frac, index=df.index)

    abs_ret = close.pct_change().abs()

    # Se calculan amp_media y mov_barra solo sobre barras OPERABLES,
    # usando exclusivamente valores PASADOS (shift(1) antes del rolling)
    # para no incurrir en look-ahead.
    op_index = df.index[operable]

    range_pct_op = range_pct.loc[op_index]
    amp_media_op = range_pct_op.shift(1).rolling(vent, min_periods=vent).mean()

    abs_ret_op = abs_ret.loc[op_index]
    mov_barra_op = abs_ret_op.shift(1).rolling(vent, min_periods=vent).mean()

    amp_media = amp_media_op.reindex(df.index).ffill()
    mov_barra = mov_barra_op.reindex(df.index).ffill()

    out = pd.DataFrame(
        {
            "range_pct": range_pct,
            "body_frac": body_frac,
            "amp_media": amp_media,
            "mov_barra": mov_barra,
            "operable": operable.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dose, churn, vent, obj_bar, hold):
    ind = indicators(df, dose, churn, vent, obj_bar, hold)

    operable = ind["operable"].astype(bool)
    amp_media = ind["amp_media"]
    mov_barra = ind["mov_barra"]
    range_pct = ind["range_pct"]
    body_frac = ind["body_frac"]

    high = df["high"]
    low = df["low"]
    close = df["close"]

    valid = amp_media.notna() & mov_barra.notna() & range_pct.notna() & body_frac.notna()

    base_entry_cond = (
        operable
        & valid
        & (high > low)
        & (range_pct >= dose * amp_media)
        & (body_frac <= churn)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Piso de 0.8 movimientos de barra: el objetivo nunca puede caer por
    # debajo del ruido de una sola barra, forzando un horizonte real.
    obj_bar_eff = max(obj_bar, 0.8)

    in_position = False
    entry_price = None
    target = None
    bars_held = 0

    close_vals = close.values
    operable_vals = operable.values
    entry_cond_vals = base_entry_cond.values
    mov_barra_vals = mov_barra.values

    for i in range(n):
        if not operable_vals[i]:
            continue

        if in_position:
            bars_held += 1
            c = close_vals[i]
            if c >= target or bars_held >= hold:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                target = None
                bars_held = 0
            continue

        if entry_cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            frozen_mov = mov_barra_vals[i]
            target = entry_price * (1 + obj_bar_eff * frozen_mov)
            bars_held = 0

    return entries, exits