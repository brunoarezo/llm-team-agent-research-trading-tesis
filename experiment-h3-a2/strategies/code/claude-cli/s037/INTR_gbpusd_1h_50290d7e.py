import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_mult": (0.3, 1.5, "float"),
    "hold_bars": (2, 10, "int"),
    "asia_start_h": (0, 5, "int"),
    "asia_end_h": (6, 11, "int"),
}


def _session_asia_range(df, asia_start_h, asia_end_h):
    """Rango high-low de la sesión asiática (ventana horaria fija), calculado
    solo con la sesión previa ya CERRADA. Devuelve una Serie alineada con df
    que contiene, para cada barra, el rango asiático del día en curso (una
    vez cerrada esa ventana) propagado hacia adelante hasta el día siguiente."""
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    is_asia = (hours >= asia_start_h) & (hours < asia_end_h)

    high = df["high"].where(is_asia)
    low = df["low"].where(is_asia)

    # máximo/mínimo acumulado dentro de cada día, solo en horas asiáticas
    grp = pd.Series(day, index=idx)
    asia_high_cum = high.groupby(grp).cummax()
    asia_low_cum = low.groupby(grp).cummin()

    # el rango final de la sesión asiática de un día es el último valor
    # observado dentro de la ventana asiática de ese día
    asia_high_final = asia_high_cum.where(is_asia).groupby(grp).ffill()
    asia_low_final = asia_low_cum.where(is_asia).groupby(grp).ffill()

    # Una vez terminada la ventana asiática (hours >= asia_end_h), el rango
    # queda fijo (ya cerrado) y se mantiene constante durante el resto del día,
    # usando SOLO información ya conocida (ffill, nunca bfill).
    asia_high_fixed = asia_high_final.groupby(grp).ffill()
    asia_low_fixed = asia_low_final.groupby(grp).ffill()

    asia_range = asia_high_fixed - asia_low_fixed
    return asia_high_fixed, asia_low_fixed, asia_range


def _daily_atr(df, atr_n):
    """ATR calculado sobre barras diarias equivalentes (resample a 1D),
    usando solo datos ya cerrados, y luego reindexado hacia atrás (ffill)
    a la resolución horaria sin usar información futura."""
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])

    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_daily = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # El ATR de un día D solo se conoce con el cierre de D. Para usarlo de
    # forma causal en barras intradía de D+1 en adelante, lo desplazamos un
    # día y reindexamos: en el día D+1 disponemos del ATR calculado hasta el
    # cierre de D (shift(1), no futuro).
    atr_available = atr_daily.shift(1)

    # reindexar a la resolución horaria: cada barra horaria del día D usa el
    # último ATR diario disponible antes o en ese día (ffill sobre el índice
    # diario, luego reindex hacia la serie horaria por día)
    atr_by_day = atr_available.reindex(df.index.normalize())
    atr_by_day.index = df.index
    return atr_by_day


def indicators(df, atr_n, comp_mult, hold_bars, asia_start_h, asia_end_h):
    asia_high, asia_low, asia_range = _session_asia_range(df, asia_start_h, asia_end_h)
    atr = _daily_atr(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["asia_range"] = asia_range
    out["atr_daily_available"] = atr
    out["compression_threshold"] = comp_mult * atr
    out["is_compressed"] = asia_range < out["compression_threshold"]
    out["above_asia_high"] = df["close"] > asia_high
    out["hour"] = df.index.hour
    out["is_entry_hour"] = out["hour"] == asia_end_h
    return out


def generate_signals(df, atr_n, comp_mult, hold_bars, asia_start_h, asia_end_h):
    ind = indicators(df, atr_n, comp_mult, hold_bars, asia_start_h, asia_end_h)

    ny_close_hour = 21  # hora fija de cierre de la ventana Londres-NY (23:00 UTC aprox)

    entries = (
        ind["is_entry_hour"]
        & ind["is_compressed"]
        & ind["above_asia_high"]
        & ind["asia_range"].notna()
        & ind["atr_daily_available"].notna()
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    hours = df.index.hour.values

    for pos in entry_positions:
        exit_by_hold = pos + hold_bars
        exit_pos = None
        # buscar el cierre de la ventana NY (primera barra con hour == ny_close_hour
        # a partir de la entrada) o el límite de hold_bars, lo que ocurra antes
        limit = min(exit_by_hold, n - 1)
        found_ny_close = False
        for j in range(pos + 1, limit + 1):
            if hours[j] == ny_close_hour:
                exit_pos = j
                found_ny_close = True
                break
        if not found_ny_close:
            exit_pos = limit
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits