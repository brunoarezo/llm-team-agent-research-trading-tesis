import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_bloque": (0, 5, "int"),
    "n_ctx": (3, 20, "int"),
    "filtro_ctx": (-0.03, 0.03, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, dia_entrada, hora_bloque, n_ctx, filtro_ctx, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_range_pct = (high - low) / close

    # Retorno acumulado de las ultimas n_ctx barras cerradas antes de la barra actual
    ctx_return = close.shift(1).pct_change(n_ctx)

    # Rango medio (fraccional) de las ultimas n_ctx barras cerradas antes de la barra actual
    avg_range_pct = bar_range_pct.shift(1).rolling(n_ctx).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour_block = pd.Series(df.index.hour // 4, index=df.index)

    out = pd.DataFrame(
        {
            "ctx_return": ctx_return,
            "avg_range_pct": avg_range_pct,
            "dow": dow,
            "hour_block": hour_block,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_bloque, n_ctx, filtro_ctx, hold_bars):
    ind = indicators(df, dia_entrada, hora_bloque, n_ctx, filtro_ctx, hold_bars)
    close = df["close"]

    raw_entry = (
        (ind["dow"] == dia_entrada)
        & (ind["hour_block"] == hora_bloque)
        & (ind["ctx_return"] <= filtro_ctx)
    )
    raw_entry = raw_entry.fillna(False).to_numpy()

    avg_range_pct = ind["avg_range_pct"].to_numpy()
    close_vals = close.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    target_pct = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            cum_ret = (close_vals[i] - entry_price) / entry_price
            hit_target = (not np.isnan(target_pct)) and (cum_ret > target_pct)

            if hit_target or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                target_pct = np.nan
                bars_held = 0
            continue

        if raw_entry[i] and not np.isnan(avg_range_pct[i]):
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            target_pct = avg_range_pct[i]
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s