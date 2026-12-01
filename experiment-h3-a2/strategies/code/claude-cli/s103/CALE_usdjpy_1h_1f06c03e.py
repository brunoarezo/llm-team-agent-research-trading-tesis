import pandas as pd
import numpy as np

PARAM_SPACE = {
    "shock_mult": (1.5, 5.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 3, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "signo_previo": (-1, 1, "int"),
}


def _prev_day_return_and_range(df):
    # Retorno y rango de la jornada calendario ANTERIOR, ya cerrada,
    # alineados sin usar información futura: para cada barra se toma
    # el retorno/rango del día calendario anterior completo (calculado
    # con datos ya cerrados) y se propaga hacia adelante (ffill), nunca
    # hacia atrás.
    day = df.index.normalize()
    daily_open = df["open"].groupby(day).transform("first")
    daily_close = df["close"].groupby(day).transform("last")
    daily_high = df["high"].groupby(day).transform("max")
    daily_low = df["low"].groupby(day).transform("min")

    # Serie por día (una fila por día calendario) para poder desplazar
    # de forma segura al día anterior sin mirar el futuro intradía.
    daily_df = pd.DataFrame({
        "o": daily_open,
        "c": daily_close,
        "h": daily_high,
        "l": daily_low,
    })
    daily_df = daily_df.groupby(day).first()

    daily_ret = (daily_df["c"] - daily_df["o"]) / daily_df["o"]
    daily_range = daily_df["h"] - daily_df["l"]

    prev_ret = daily_ret.shift(1)
    prev_range = daily_range.shift(1)

    # Mapear de vuelta al índice intradía: cada barra recibe el valor
    # del día calendario anterior (nunca del día en curso ni futuro).
    prev_ret_intraday = day.map(prev_ret)
    prev_range_intraday = day.map(prev_range)

    return pd.Series(prev_ret_intraday, index=df.index), pd.Series(prev_range_intraday, index=df.index)


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def _tokyo_fixing_bar_mask(df):
    # Barra fija: la última barra de 1h antes de la ventana de fixing
    # de Tokio (09:55 JST). Se asume índice en horario del broker/UTC
    # y se aproxima la ventana de fixing a la hora 8 (UTC), que precede
    # a las 09:55 JST (UTC+9 -> 00:55 UTC). Se usa una hora fija de la
    # sesión asiática (hora 8) como proxy estable de "última barra antes
    # del fixing" sin convertir explícitamente zonas horarias, ya que el
    # contrato no garantiza tz-aware index. Esto mantiene la hora FIJA
    # (no es un parámetro libre).
    hours = df.index.hour
    return hours == 8


def indicators(df, shock_mult, atr_n, hold_bars, stop_atr, signo_previo):
    prev_ret, prev_range = _prev_day_return_and_range(df)
    atr = _atr(df, atr_n)
    shock_threshold = shock_mult * atr
    fixing_bar = _tokyo_fixing_bar_mask(df)

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = prev_ret
    out["prev_day_range"] = prev_range
    out["atr"] = atr
    out["shock_threshold"] = shock_threshold
    out["is_shock_day"] = prev_range > shock_threshold
    out["fixing_bar"] = fixing_bar.astype(float)
    out["signo_previo_match"] = np.where(
        signo_previo >= 0, prev_ret > 0, prev_ret < 0
    ).astype(float)
    return out


def generate_signals(df, shock_mult, atr_n, hold_bars, stop_atr, signo_previo):
    ind = indicators(df, shock_mult, atr_n, hold_bars, stop_atr, signo_previo)

    prev_ret = ind["prev_day_return"]
    prev_range = ind["prev_day_range"]
    atr = ind["atr"]
    fixing_bar = ind["fixing_bar"] > 0.5

    if signo_previo >= 0:
        direction_ok = prev_ret > 0
    else:
        direction_ok = prev_ret < 0

    not_shock = prev_range <= (shock_mult * atr)

    valid_data = prev_ret.notna() & prev_range.notna() & atr.notna()

    entries = fixing_bar & direction_ok & not_shock & valid_data
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    atr_vals = atr.to_numpy()

    for pos in entry_positions:
        entry_price = close[pos]
        entry_atr = atr_vals[pos]
        target_pos = min(pos + hold_bars, n - 1)

        exit_pos = target_pos
        if not np.isnan(entry_atr):
            stop_level = entry_price - stop_atr * entry_atr
            for j in range(pos + 1, target_pos + 1):
                if close[j] <= stop_level:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits