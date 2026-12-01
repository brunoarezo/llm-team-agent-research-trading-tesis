import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_ini": (0, 6, "int"),
    "asia_fin": (3, 10, "int"),
    "hora_londres": (5, 13, "int"),
    "rng_n": (10, 50, "int"),
    "hold_bars": (2, 10, "int"),
}


def _asian_levels(df, asia_ini, asia_fin):
    """Todo lo que sigue es causal: cummax/cummin sólo usan la barra actual
    y las anteriores dentro del mismo día; el ffill posterior sólo propaga
    hacia adelante valores ya conocidos, nunca hacia atrás."""
    hour = df.index.hour
    date = pd.Series(df.index.normalize(), index=df.index)
    asia_mask = pd.Series((hour >= asia_ini) & (hour < asia_fin), index=df.index)

    high_masked = df["high"].where(asia_mask)
    low_masked = df["low"].where(asia_mask)
    close_masked = df["close"].where(asia_mask)

    # rango asiático "en construcción": máximo/mínimo acumulado dentro de la
    # ventana asiática de cada día, mantenido (ffill) el resto del día.
    asian_high = high_masked.groupby(date).cummax().groupby(date).ffill()
    asian_low = low_masked.groupby(date).cummin().groupby(date).ffill()

    # agregados por día completo, usados únicamente como historia (vía
    # shift(1) más abajo) para construir la mediana de referencia: para
    # cualquier día ya cerrado no hay información futura en usarlos.
    daily_high = high_masked.groupby(date).max()
    daily_low = low_masked.groupby(date).min()
    daily_ref_close = close_masked.groupby(date).last()
    daily_range_pct = (daily_high - daily_low) / daily_ref_close

    return asian_high, asian_low, date, daily_range_pct


def indicators(df, asia_ini, asia_fin, hora_londres, rng_n, hold_bars):
    asian_high, asian_low, date, daily_range_pct = _asian_levels(df, asia_ini, asia_fin)

    asian_mid = (asian_high + asian_low) / 2.0

    # amplitud relativa del rango de HOY: se construye a partir de la serie
    # ya causal (cummax/cummin), por lo que en cualquier barra sólo refleja
    # lo observado hasta esa barra, nunca el cierre final del día.
    today_rng_pct = (asian_high - asian_low) / df["close"]

    # mediana histórica de los últimos rng_n días, excluyendo el día en
    # curso (shift(1)): compara hoy contra días ya cerrados en el pasado.
    min_periods = max(3, rng_n // 3)
    baseline_daily = daily_range_pct.rolling(rng_n, min_periods=min_periods).median().shift(1)
    baseline_rng_pct = date.map(baseline_daily)

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_mid"] = asian_mid
    out["today_rng_pct"] = today_rng_pct
    out["baseline_rng_pct"] = baseline_rng_pct
    out["compressed"] = today_rng_pct < baseline_rng_pct
    out["hour"] = df.index.hour
    return out


def generate_signals(df, asia_ini, asia_fin, hora_londres, rng_n, hold_bars):
    ind = indicators(df, asia_ini, asia_fin, hora_londres, rng_n, hold_bars)

    hour = ind["hour"]
    asian_high = ind["asian_high"]
    asian_mid = ind["asian_mid"]
    compressed = ind["compressed"].fillna(False)

    breakout_ready = (
        (hour >= hora_londres)
        & asian_high.notna()
        & (df["close"] > asian_high)
        & compressed
    )

    n = len(df)
    close = df["close"].to_numpy()
    breakout_arr = breakout_ready.to_numpy()
    mid_arr = asian_mid.to_numpy()
    date_arr = pd.Series(df.index.normalize(), index=df.index).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_pos = -1
    day_traded = False
    current_date = None

    for i in range(n):
        d = date_arr[i]
        if d != current_date:
            current_date = d
            day_traded = False  # nuevo día -> vuelve a estar disponible una entrada

        if in_position:
            bars_held = i - entry_pos
            mid_val = mid_arr[i]
            mid_break = (not np.isnan(mid_val)) and close[i] < mid_val
            time_up = bars_held >= hold_bars
            if mid_break or time_up:
                exits[i] = True
                in_position = False
                entry_pos = -1
        else:
            if (not day_traded) and breakout_arr[i]:
                entries[i] = True
                in_position = True
                entry_pos = i
                day_traded = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits