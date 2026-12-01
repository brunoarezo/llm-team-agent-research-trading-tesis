import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_min": (1, 4, "int"),
    "hold_max": (1, 8, "int"),
}


def _per_day_maps(df):
    """Construye, sin usar información futura, las series auxiliares:
    - down: 1 si close < open en esa barra, 0 si no.
    - hour: hora del bróker de cada barra.
    - date: fecha (jornada) de cada barra.
    - b4_mapped, b8_mapped: el valor de 'down' en las barras de hora 4 y 8
      de la MISMA jornada, propagado a todas las barras de esa jornada
      (en particular a la barra de hora 12, que es la única donde se usa,
      y esos valores ya ocurrieron en el pasado respecto a ella).
    - close4_mapped, close8_mapped: cierres de las barras de hora 4 y 8
      de la misma jornada, propagados igual.
    """
    close = df["close"]
    open_ = df["open"]
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    down = (close < open_).astype(int)

    mask4 = hour == 4
    mask8 = hour == 8

    b4_by_date = down[mask4].groupby(date[mask4]).first()
    b8_by_date = down[mask8].groupby(date[mask8]).first()
    close4_by_date = close[mask4].groupby(date[mask4]).first()
    close8_by_date = close[mask8].groupby(date[mask8]).first()

    b4_mapped = date.map(b4_by_date)
    b8_mapped = date.map(b8_by_date)
    close4_mapped = date.map(close4_by_date)
    close8_mapped = date.map(close8_by_date)

    return hour, date, down, b4_mapped, b8_mapped, close4_mapped, close8_mapped


def indicators(df, d_min, hold_max):
    hour, date, down, b4_mapped, b8_mapped, close4_mapped, close8_mapped = _per_day_maps(df)

    d = pd.Series(np.nan, index=df.index)
    ref = pd.Series(np.nan, index=df.index)

    is_h12 = hour == 12
    valid = is_h12 & b4_mapped.notna() & b8_mapped.notna() & close4_mapped.notna() & close8_mapped.notna()

    d.loc[valid] = b4_mapped.loc[valid] + b8_mapped.loc[valid] + down.loc[valid]
    ref.loc[valid] = (close4_mapped.loc[valid] + close8_mapped.loc[valid] + df["close"].loc[valid]) / 3.0

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["down"] = down
    out["d"] = d
    out["ref"] = ref
    return out


def generate_signals(df, d_min, hold_max):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ind = indicators(df, d_min, hold_max)
    hour = ind["hour"].to_numpy()
    d = ind["d"].to_numpy()
    ref_vals = ind["ref"].to_numpy()
    close = df["close"].to_numpy()

    entry_cond = np.zeros(n, dtype=bool)
    valid_h12 = ~np.isnan(d)
    entry_cond[valid_h12] = d[valid_h12] >= d_min

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    ref_price = np.nan

    for i in range(n):
        if in_position:
            operable = hour[i] != 0
            if operable:
                bars_since_entry = i - entry_idx
                hit_ref = close[i] >= ref_price
                hit_hold = bars_since_entry >= hold_max
                if hit_ref or hit_hold:
                    exits_arr[i] = True
                    in_position = False
                    entry_idx = -1
                    ref_price = np.nan
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                ref_price = ref_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits