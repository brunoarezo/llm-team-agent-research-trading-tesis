import pandas as pd
import numpy as np

PARAM_SPACE = {
    "local_block_end": (1, 23, "int"),
    "conc_mult": (0.0, 1.5, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_len": (10, 200, "int"),
    "stop_mult": (1.0, 4.0, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def _local_block_return(df, local_block_end):
    """
    Para cada barra que sea la PRIMERA barra no local del día, calcula el
    retorno del bloque local de ese mismo día (cierre de la última barra
    local / apertura de la primera barra local - 1). En el resto de las
    barras (incluidas las del propio bloque local) queda NaN: ese valor
    solo existe una vez que todo el bloque local del día ya cerró, por lo
    que nunca se usa información del futuro respecto a la barra en la que
    se expone.
    """
    hour = df.index.hour
    is_local = hour < local_block_end
    day = pd.Series(df.index.normalize(), index=df.index)

    local_part = pd.DataFrame(
        {"open": df["open"], "close": df["close"], "day": day}
    )[is_local]

    if len(local_part) == 0:
        return pd.Series(np.nan, index=df.index), is_local

    grp = local_part.groupby("day")
    first_open = grp["open"].first()
    last_close = grp["close"].last()
    local_ret_by_day = (last_close / first_open) - 1.0

    nonlocal_mask = ~is_local
    nonlocal_order = (
        pd.Series(0, index=df.index[nonlocal_mask])
        .groupby(day[nonlocal_mask])
        .cumcount()
    )
    is_first_nonlocal = pd.Series(False, index=df.index)
    is_first_nonlocal.loc[nonlocal_mask] = (nonlocal_order.values == 0)

    mapped = day.map(local_ret_by_day)
    out = pd.Series(np.nan, index=df.index)
    out[is_first_nonlocal] = mapped[is_first_nonlocal]

    return out, is_local


def indicators(df, local_block_end, conc_mult, hold_bars, atr_len, stop_mult):
    atr = _atr(df, atr_len)
    atr_prev = atr.shift(1)  # ATR conocido al abrir la barra (sin la barra actual)

    local_block_return, is_local = _local_block_return(df, local_block_end)

    threshold = -conc_mult * atr_prev / df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["is_local_hour"] = is_local.astype(float)
    out["local_block_return"] = local_block_return
    out["conc_threshold"] = threshold
    return out


def generate_signals(df, local_block_end, conc_mult, hold_bars, atr_len, stop_mult):
    ind = indicators(df, local_block_end, conc_mult, hold_bars, atr_len, stop_mult)

    local_block_return = ind["local_block_return"]
    threshold = ind["conc_threshold"]
    atr_prev = ind["atr_prev"]

    raw_entry_signal = (
        local_block_return.notna()
        & threshold.notna()
        & (local_block_return < threshold)
    )

    n = len(df)
    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_prev_arr = atr_prev.to_numpy()
    signal_arr = raw_entry_signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_price = -np.inf

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if low_arr[i] <= stop_price:
                exits[i] = True
                in_position = False
                continue
            if bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                continue

        if (not in_position) and signal_arr[i] and not np.isnan(atr_prev_arr[i]):
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = open_arr[i]
            stop_price = entry_price - stop_mult * atr_prev_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits