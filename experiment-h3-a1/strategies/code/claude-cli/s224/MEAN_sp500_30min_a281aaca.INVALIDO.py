import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_desvio": (0.5, 3.0, "float"),
    "vol_n": (10, 90, "int"),
    "trend_n": (10, 200, "int"),
    "hold_bars": (5, 60, "int"),
    "exit_k": (0.5, 3.0, "float"),
}


def _is_us_dst(idx):
    """
    Devuelve un array booleano indicando si cada timestamp (asumido en UTC)
    cae dentro del horario de verano estadounidense (DST), usando la regla
    real: DST va desde el segundo domingo de marzo (02:00 hora local, que
    en tiempo estandar EST = UTC-5 equivale a 07:00 UTC) hasta el primer
    domingo de noviembre (02:00 hora local, que en EDT = UTC-4 equivale a
    06:00 UTC). Es aritmetica de calendario, no usa precios ni datos futuros.
    """
    ts = pd.Series(pd.DatetimeIndex(idx), index=idx)
    years = ts.dt.year
    start_map = {}
    end_map = {}
    for y in years.unique():
        y = int(y)
        march1 = pd.Timestamp(year=y, month=3, day=1)
        dow = march1.weekday()  # Monday=0 ... Sunday=6
        first_sunday_march = march1 + pd.Timedelta(days=(6 - dow) % 7)
        second_sunday_march = first_sunday_march + pd.Timedelta(days=7)

        nov1 = pd.Timestamp(year=y, month=11, day=1)
        dow_n = nov1.weekday()
        first_sunday_nov = nov1 + pd.Timedelta(days=(6 - dow_n) % 7)

        start_map[y] = second_sunday_march + pd.Timedelta(hours=7)
        end_map[y] = first_sunday_nov + pd.Timedelta(hours=6)

    dst_start = years.map(start_map)
    dst_end = years.map(end_map)
    is_dst = (ts >= dst_start) & (ts < dst_end)
    return is_dst.values


def indicators(df, k_desvio, vol_n, trend_n, hold_bars, exit_k):
    close = df["close"]
    idx = df.index

    # Barra de 30min cuyo cierre coincide con el cierre del contado en EEUU
    # (16:00 hora de Nueva York => 20:00 UTC en horario de verano, 21:00 UTC
    # en horario estandar).
    is_dst = _is_us_dst(idx)
    close_hour_utc = np.where(is_dst, 20, 21)
    closing_bar_arr = (idx.hour == close_hour_utc) & (idx.minute == 0)
    closing_bar = pd.Series(closing_bar_arr, index=idx)

    # Retorno del ultimo tramo de contado (la propia barra de cierre,
    # open->close de esa media hora final).
    ret_close = close.pct_change(1)

    # Volatilidad historica de ese retorno de cierre, calculada SOLO con
    # los dias anteriores (shift(1) evita usar el propio dia que se evalua)
    # y solo sobre observaciones tomadas en la barra de cierre (no en todas
    # las barras intradia).
    close_ret_only = ret_close.where(closing_bar).dropna()
    min_p = max(3, vol_n // 2)
    vol_hist = close_ret_only.rolling(vol_n, min_periods=min_p).std().shift(1)
    vol_close = vol_hist.reindex(idx).ffill()

    # Filtro estructural: tendencia de fondo sobre trend_n barras.
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    zscore_close = ret_close / vol_close.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["closing_bar"] = closing_bar.astype(float)
    out["ret_close"] = ret_close
    out["vol_close"] = vol_close
    out["sma_trend"] = sma_trend
    out["zscore_close"] = zscore_close
    return out


def generate_signals(df, k_desvio, vol_n, trend_n, hold_bars, exit_k):
    ind = indicators(df, k_desvio, vol_n, trend_n, hold_bars, exit_k)
    close = df["close"]

    closing_bar = ind["closing_bar"] > 0.5
    ret_close = ind["ret_close"]
    vol_close = ind["vol_close"]
    sma_trend = ind["sma_trend"]

    valid = closing_bar & vol_close.notna() & sma_trend.notna() & ret_close.notna()
    raw_entry = valid & (ret_close < -k_desvio * vol_close) & (close > sma_trend)

    n = len(df)
    close_vals = close.values
    raw_entry_vals = raw_entry.values
    vol_vals = vol_close.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_price = np.nan
    entry_vol = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_i = i
                entry_price = close_vals[i]
                v = vol_vals[i]
                entry_vol = v if (np.isfinite(v) and v > 0) else np.nan
        else:
            price = close_vals[i]
            bars_held = i - entry_i
            exit_now = False

            if np.isfinite(entry_vol) and entry_price > 0:
                move_ratio = (price - entry_price) / entry_price
                if move_ratio >= exit_k * entry_vol:
                    exit_now = True  # la reversion ya se produjo, no queda mas prima
                elif move_ratio <= -exit_k * entry_vol:
                    exit_now = True  # la debilidad era informada, se corta la perdida

            if bars_held >= hold_bars:
                exit_now = True  # salida temporal por defecto

            if exit_now:
                exits[i] = True
                in_position = False
                entry_i = -1
                entry_price = np.nan
                entry_vol = np.nan

    if in_position:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s