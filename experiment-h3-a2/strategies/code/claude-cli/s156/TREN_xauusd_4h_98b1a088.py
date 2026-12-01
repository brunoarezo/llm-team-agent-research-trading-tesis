import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lento": (30, 150, "int"),
    "pendiente_n": (3, 20, "int"),
    "comp_bars": (10, 40, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "chand_atr": (1.5, 5.0, "float"),
}


def indicators(df, ma_lento, pendiente_n, comp_bars, comp_pct, chand_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_lento).mean()
    ma_slope = ma - ma.shift(pendiente_n)

    ret = close.pct_change()
    vol = ret.rolling(comp_bars).std()

    vol_pct_rank = vol.rolling(250).apply(
        lambda x: (x <= x[-1]).sum() / len(x) * 100.0, raw=True
    )

    comp_high = close.rolling(comp_bars).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_lento"] = ma
    out["ma_slope"] = ma_slope
    out["vol_comp"] = vol
    out["vol_pct_rank"] = vol_pct_rank
    out["comp_high_prev"] = comp_high.shift(1)
    out["atr"] = atr
    return out


def generate_signals(df, ma_lento, pendiente_n, comp_bars, comp_pct, chand_atr):
    close = df["close"]
    ind = indicators(df, ma_lento, pendiente_n, comp_bars, comp_pct, chand_atr)

    ma = ind["ma_lento"]
    ma_slope = ind["ma_slope"]
    vol_pct_rank = ind["vol_pct_rank"]
    comp_high_prev = ind["comp_high_prev"]
    atr = ind["atr"]

    regimen = (close > ma) & (ma_slope > 0)
    compresion = vol_pct_rank < comp_pct
    disparo = close > comp_high_prev

    entries_raw = regimen & compresion & disparo
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = np.nan

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                max_close_since_entry = close_vals[i]
        else:
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            atr_i = atr_vals[i]
            ma_i = ma_vals[i]

            trailing_stop = (
                (not np.isnan(atr_i))
                and (close_vals[i] < max_close_since_entry - chand_atr * atr_i)
            )
            ma_stop = (not np.isnan(ma_i)) and (close_vals[i] < ma_i)

            if trailing_stop or ma_stop:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = np.nan

    return entries, exits