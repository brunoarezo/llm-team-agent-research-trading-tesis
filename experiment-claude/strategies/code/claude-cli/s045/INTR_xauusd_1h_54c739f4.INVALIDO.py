import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ref": (10, 60, "int"),
    "range_pct": (0.3, 1.5, "float"),
    "min_move": (0.05, 0.6, "float"),
    "hold_bars": (2, 16, "int"),
}


def _asian_and_ref_stats(df, n_ref):
    """
    Calcula, sobre barras horarias ya cerradas:
      - agregados del tramo asiático (00:00-06:00 UTC) del día en curso
      - referencias históricas (mediana de rango asiático y ATR diario)
        usando exclusivamente días PREVIOS ya cerrados (sin lookahead)
    Convención: cada barra horaria está etiquetada por su hora de APERTURA,
    de modo que la barra hour=5 (05:00-06:00) es la última del tramo
    asiático y cierra a las 06:00 UTC; la barra hour=6 (06:00-07:00) es la
    primera que cierra a partir de las 07:00 UTC (barra de entrada).
    """
    idx = df.index
    hour = idx.hour
    day = pd.Series(idx.normalize(), index=idx)

    asian_mask = hour < 6
    sub = df.loc[asian_mask]
    grp = day[asian_mask]

    asia_daily = sub.groupby(grp).agg(
        a_open=("open", "first"),
        a_close=("close", "last"),
        a_high=("high", "max"),
        a_low=("low", "min"),
    )
    asia_daily["a_range"] = asia_daily["a_high"] - asia_daily["a_low"]
    asia_daily["a_ret"] = asia_daily["a_close"] - asia_daily["a_open"]

    # mediana de rango asiático de los ULTIMOS n_ref dias, sin incluir el dia actual
    ref_median_range_daily = (
        asia_daily["a_range"].shift(1).rolling(n_ref, min_periods=n_ref).median()
    )

    # ATR diario (usando OHLC completo del dia) sobre los ultimos n_ref dias previos
    daily_full = df.groupby(day).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily_full["close"].shift(1)
    tr = pd.concat(
        [
            daily_full["high"] - daily_full["low"],
            (daily_full["high"] - prev_close).abs(),
            (daily_full["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily_ref = tr.rolling(n_ref, min_periods=n_ref).mean().shift(1)

    # mapear agregados diarios de vuelta a las barras horarias
    asia_ret = day.map(asia_daily["a_ret"])
    asia_range = day.map(asia_daily["a_range"])
    asia_open = day.map(asia_daily["a_open"])
    ref_median_range = day.map(ref_median_range_daily)
    ref_atr = day.map(atr_daily_ref)

    # los valores del tramo asiatico del dia en curso solo se conocen
    # a partir de que dicho tramo cierra (hour >= 6); antes, NaN
    known_mask = pd.Series(hour >= 6, index=idx)
    asia_ret = asia_ret.where(known_mask)
    asia_range = asia_range.where(known_mask)
    asia_open = asia_open.where(known_mask)

    return asia_ret, asia_range, asia_open, ref_median_range, ref_atr


def indicators(df, n_ref, range_pct, min_move, hold_bars):
    _ = hold_bars  # no afecta los indicadores continuos, solo la salida
    asia_ret, asia_range, asia_open, ref_median_range, ref_atr = _asian_and_ref_stats(
        df, n_ref
    )

    range_threshold = range_pct * ref_median_range
    move_threshold = min_move * ref_atr

    out = pd.DataFrame(
        {
            "asia_ret": asia_ret,
            "asia_range": asia_range,
            "asia_open": asia_open,
            "ref_median_range": ref_median_range,
            "ref_atr": ref_atr,
            "range_threshold": range_threshold,
            "move_threshold": move_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ref, range_pct, min_move, hold_bars):
    ind = indicators(df, n_ref, range_pct, min_move, hold_bars)
    hour = df.index.hour

    valid = (
        (hour == 6)
        & ind["asia_ret"].notna()
        & ind["ref_median_range"].notna()
        & ind["ref_atr"].notna()
    )

    cond_a = ind["asia_ret"] < 0
    cond_b = ind["asia_range"] < ind["range_threshold"]
    cond_c = (-ind["asia_ret"]) >= ind["move_threshold"]

    entry_mask = (valid & cond_a & cond_b & cond_c).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries[entry_mask] = True

    n = len(df)
    close = df["close"].to_numpy()
    level_arr = ind["asia_open"].to_numpy()

    hold_bars_int = max(1, int(round(hold_bars)))
    entry_positions = np.flatnonzero(entry_mask.to_numpy())

    for pos in entry_positions:
        level = level_arr[pos]
        end_pos = min(pos + hold_bars_int, n - 1)
        exit_pos = end_pos
        for j in range(pos + 1, end_pos + 1):
            if close[j] >= level:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits