import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_atr": (0.5, 3.0, "float"),
    "vol_factor": (0.7, 2.5, "float"),
    "hold": (2, 16, "int"),
}

_DECISION_HOURS = (4, 8, 12, 16)


def _true_range(high, low, close):
    prev_close = close.shift(1)
    a = high - low
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _filtered_indicators(df):
    # Serie de 4h sin las barras de las 00:00 (su extremo es en parte hueco de rollover)
    filt = df[df.index.hour != 0]
    close = filt["close"]
    high = filt["high"]
    low = filt["low"]
    tr = _true_range(high, low, close)

    media = close.rolling(20, min_periods=20).mean()
    atr_pct = tr.rolling(30, min_periods=30).mean() / close
    ret = close.pct_change()
    vol = ret.rolling(30, min_periods=30).std()
    mediana_vol = vol.rolling(250, min_periods=250).median()
    return media, atr_pct, vol, mediana_vol


def indicators(df, d_atr, vol_factor, hold):
    media, atr_pct, vol, mediana_vol = _filtered_indicators(df)

    media_full = media.reindex(df.index)
    atr_pct_full = atr_pct.reindex(df.index)
    vol_full = vol.reindex(df.index)
    mediana_vol_full = mediana_vol.reindex(df.index)

    umbral_compra = media_full - d_atr * atr_pct_full * df["close"]
    umbral_vol = vol_factor * mediana_vol_full

    out = pd.DataFrame(index=df.index)
    out["media20"] = media_full
    out["atr_pct30"] = atr_pct_full
    out["vol30"] = vol_full
    out["mediana_vol250"] = mediana_vol_full
    out["umbral_compra"] = umbral_compra
    out["umbral_vol"] = umbral_vol
    return out


def generate_signals(df, d_atr, vol_factor, hold):
    media, atr_pct, vol, mediana_vol = _filtered_indicators(df)

    media_full = media.reindex(df.index)
    atr_pct_full = atr_pct.reindex(df.index)
    vol_full = vol.reindex(df.index)
    mediana_vol_full = mediana_vol.reindex(df.index)

    close = df["close"]
    hour = df.index.hour

    is_decision = np.isin(hour, _DECISION_HOURS)
    is_mid = (hour == 0)

    umbral_compra = media_full - d_atr * atr_pct_full * close
    buy_cond = (
        (close <= umbral_compra)
        & (vol_full >= vol_factor * mediana_vol_full)
        & media_full.notna()
        & atr_pct_full.notna()
        & vol_full.notna()
        & mediana_vol_full.notna()
    )
    buy_arr = buy_cond.to_numpy() & is_decision

    recovery_arr = (
        (close.to_numpy() >= media_full.to_numpy())
        & media_full.notna().to_numpy()
        & (~is_mid)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    def adjust(pos):
        # si cae en barra de las 00:00, avanza a la primera operable (04:00)
        while pos < n and is_mid[pos]:
            pos += 1
        return pos

    hold_n = int(hold)
    in_position = False
    i = 0
    while i < n:
        if not in_position:
            if i < n - 1 and buy_arr[i]:
                # las barras de decision son 4/8/12/16, la siguiente siempre es operable
                exec_pos = i + 1
                if exec_pos < n:
                    entries[exec_pos] = True
                    in_position = True
                    entry_pos = exec_pos
                    hold_exec = adjust(entry_pos + hold_n)

                    exit_exec = None
                    limit = entry_pos + hold_n
                    j = entry_pos
                    while j < n and j < limit:
                        if recovery_arr[j]:
                            exit_exec = adjust(j + 1)
                            break
                        j += 1

                    if exit_exec is None or exit_exec > hold_exec:
                        exit_exec = hold_exec
                    if exit_exec >= n:
                        exit_exec = n - 1

                    exits[exit_exec] = True
                    in_position = False
                    i = exit_exec
                    continue
        i += 1

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)