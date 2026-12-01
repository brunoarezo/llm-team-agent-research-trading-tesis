import pandas as pd
import numpy as np

PARAM_SPACE = {
    "frac_q": (0.1, 0.5, "float"),
    "w_sess": (2, 10, "int"),
    "t_atr": (0.2, 1.3, "float"),
    "hold_mult": (1, 4, "int"),
}


def indicators(df, frac_q, w_sess, t_atr, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    # Solo los bloques de hora 8 y hora 12 cuentan para el rango europeo.
    eu_mask = hour.isin([8, 12])
    eu_high = high.where(eu_mask)
    eu_low = low.where(eu_mask)

    tmp = pd.DataFrame({"day": day.values, "eu_high": eu_high.values, "eu_low": eu_low.values},
                        index=df.index)

    # Agregados por dia completo (hora8/hora12). Se usan SOLO desplazados
    # un dia hacia adelante (shift) para que un dia nunca use su propio
    # agregado completo (que podria incluir su propia barra de hora 12
    # vista "desde fuera", evitando cualquier filtracion dentro del mismo dia).
    daily_high = tmp.groupby("day")["eu_high"].max()
    daily_low = tmp.groupby("day")["eu_low"].min()

    prior_high = daily_high.rolling(window=w_sess, min_periods=1).max().shift(1)
    prior_low = daily_low.rolling(window=w_sess, min_periods=1).min().shift(1)

    prior_high_row = day.map(prior_high)
    prior_low_row = day.map(prior_low)

    # Acumulado DENTRO del dia en curso, hasta la barra actual inclusive
    # (cummax/cummin son estrictamente hacia atras: nunca usan barras futuras).
    current_cummax = tmp.groupby("day")["eu_high"].cummax()
    current_cummin = tmp.groupby("day")["eu_low"].cummin()
    current_cummax.index = df.index
    current_cummin.index = df.index

    max_eu = pd.Series(
        np.fmax(prior_high_row.values.astype(float), current_cummax.values.astype(float)),
        index=df.index,
    )
    min_eu = pd.Series(
        np.fmin(prior_low_row.values.astype(float), current_cummin.values.astype(float)),
        index=df.index,
    )

    range_eu = max_eu - min_eu
    entry_level = min_eu + frac_q * range_eu

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=30, min_periods=30).mean()

    out = pd.DataFrame(
        {
            "max_eu": max_eu,
            "min_eu": min_eu,
            "range_eu": range_eu,
            "entry_level": entry_level,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, frac_q, w_sess, t_atr, hold_mult):
    ind = indicators(df, frac_q, w_sess, t_atr, hold_mult)

    hour = df.index.hour.values
    close = df["close"].values
    entry_level = ind["entry_level"].values
    atr = ind["atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_entry_level = ~np.isnan(entry_level)
    valid_atr = ~np.isnan(atr)

    raw_entry_cond = (hour == 12) & valid_entry_level & valid_atr & (close <= entry_level)

    budget_blocks = min(int(hold_mult) * 2, 8)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            h = hour[i]
            c = close[i]
            a = atr[i]
            bars_since = i - entry_idx

            target_hit = (not np.isnan(a)) and (c >= entry_price + t_atr * a)
            # El stop solo se evalua en bloques operables (nunca en la barra 00:00).
            stop_hit = (h != 0) and (not np.isnan(a)) and (c <= entry_price - 0.9 * a)
            # El cierre forzoso tampoco se ejecuta en la barra 00:00; si cae ahi
            # se desplaza automaticamente al siguiente bloque operable (hora 04).
            forced = (bars_since >= budget_blocks) and (h != 0)

            if target_hit or stop_hit or forced:
                exits[i] = True
                in_position = False
        else:
            if raw_entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)