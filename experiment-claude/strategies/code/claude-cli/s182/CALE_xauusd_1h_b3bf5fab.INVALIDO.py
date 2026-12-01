import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.0005, 0.015, "float"),
    "rango_mult": (0.5, 4.0, "float"),
    "atr_period": (5, 40, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, gap_min, rango_mult, atr_period, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True range / ATR causal (solo usa datos hasta la barra actual)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR "del viernes": el valor de ATR calculado hasta la barra anterior
    # (evita usar el rango de la propia barra de reapertura en el ATR).
    atr_ref = atr.shift(1)

    # Identificar la primera barra de cada semana ISO usando solo el
    # historial pasado (comparación con la semana de la barra anterior).
    iso = df.index.isocalendar()
    week_key = pd.Series(
        iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), index=df.index
    )
    is_first_bar = week_key.ne(week_key.shift(1))
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = False

    # Hueco de apertura semanal: open de la primera barra vs. close previo
    # (el close previo en una barra "primera de semana" es el close del
    # viernes, porque no hay barras durante el fin de semana).
    gap = open_ / prev_close - 1.0
    rng = high - low

    # Referencia de "cierre del viernes": solo se fija en las barras de
    # reapertura y se arrastra hacia delante (ffill causal) para poder
    # compararla en las barras siguientes de la misma semana.
    friday_close = prev_close.where(is_first_bar)
    friday_close_ref = friday_close.ffill()

    entry_condition = (
        is_first_bar & (gap < -gap_min) & (rng <= rango_mult * atr_ref)
    )

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["rng"] = rng
    out["is_first_bar"] = is_first_bar.astype(float)
    out["friday_close_ref"] = friday_close_ref
    out["entry_condition"] = entry_condition.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, gap_min, rango_mult, atr_period, hold_bars):
    ind = indicators(df, gap_min, rango_mult, atr_period, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = ind["entry_condition"].to_numpy().astype(bool)
    ref_close_arr = ind["friday_close_ref"].to_numpy()
    close_arr = df["close"].to_numpy()

    in_position = False
    entry_i = -1
    ref_close = np.nan

    for i in range(n):
        if not in_position:
            # La condición se evalúa con la barra de reapertura ya cerrada
            # (índice i-1); la entrada se ejecuta en la barra siguiente (i).
            if i > 0 and entry_cond[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                ref_close = ref_close_arr[i - 1]
        else:
            bars_held = i - entry_i
            gap_closed = (not np.isnan(ref_close)) and (close_arr[i] >= ref_close)
            if gap_closed or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                ref_close = np.nan

    return entries, exits