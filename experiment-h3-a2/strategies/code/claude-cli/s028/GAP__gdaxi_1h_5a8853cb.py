import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_hueco": (0.3, 3.0, "float"),
    "frac_absorcion": (0.1, 0.9, "float"),
    "hold_bars": (2, 12, "int"),
}

EUROPEAN_CLOSE_HOUR = 16  # UTC, corte de cierre de la sesion europea
EUROPEAN_OPEN_HOUR = 7    # UTC, apertura de la sesion europea


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _sesion_context(df):
    idx = df.index
    day = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # --- cierre europeo de cada dia: ultima barra con hour < EUROPEAN_CLOSE_HOUR ---
    close_pre_close = df["close"].where(hour < EUROPEAN_CLOSE_HOUR)
    running_last = close_pre_close.groupby(day).ffill()
    daily_close = running_last.groupby(day).last()  # un valor por dia de negociacion
    prev_daily_close = daily_close.shift(1)  # valor del dia de negociacion anterior, sin fuga
    cierre_europeo_prevday = day.map(prev_daily_close)

    # --- primera barra de la sesion europea (primera con hour >= EUROPEAN_OPEN_HOUR en el dia) ---
    is_ge_open = hour >= EUROPEAN_OPEN_HOUR
    cum_ge_open = is_ge_open.groupby(day).cumsum()
    primera_barra_eu = is_ge_open & (cum_ge_open == 1)

    # --- primera barra que alcanza el corte de las 16:00 UTC (fin de la ventana) ---
    is_ge_close = hour >= EUROPEAN_CLOSE_HOUR
    cum_ge_close = is_ge_close.groupby(day).cumsum()
    primera_barra_cierre = is_ge_close & (cum_ge_close == 1)

    return day, hour, cierre_europeo_prevday, primera_barra_eu, primera_barra_cierre


def indicators(df, n_atr, umbral_hueco, frac_absorcion, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(n_atr).mean().shift(1)  # media de las n_atr barras previas, excluye la actual
    atr_safe = atr.where(atr > 0)

    _, _, cierre_europeo_prevday, primera_barra_eu, primera_barra_cierre = _sesion_context(df)

    hueco = (df["open"] - cierre_europeo_prevday) / atr_safe

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    absorcion = (df["close"] - df["low"]) / rango

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cierre_europeo_prevday"] = cierre_europeo_prevday
    out["hueco"] = hueco
    out["absorcion"] = absorcion
    out["primera_barra_eu"] = primera_barra_eu.astype(float)
    out["primera_barra_cierre"] = primera_barra_cierre.astype(float)
    return out


def generate_signals(df, n_atr, umbral_hueco, frac_absorcion, hold_bars):
    ind = indicators(df, n_atr, umbral_hueco, frac_absorcion, hold_bars)
    day, hour, cierre_europeo_prevday, primera_barra_eu, primera_barra_cierre = _sesion_context(df)

    condicion_entrada = (
        primera_barra_eu
        & (ind["hueco"] < -umbral_hueco)
        & (ind["absorcion"] >= frac_absorcion)
        & ind["hueco"].notna()
        & ind["cierre_europeo_prevday"].notna()
    )

    n = len(df)
    close = df["close"].to_numpy()
    hour_arr = hour.to_numpy()
    day_arr = day.to_numpy()
    target_arr = cierre_europeo_prevday.to_numpy()
    cond_arr = condicion_entrada.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    target_price = np.nan
    entry_day = None

    for i in range(n):
        if not in_position:
            if cond_arr[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
                target_price = target_arr[i]
                entry_day = day_arr[i]
        else:
            if i > entry_bar:
                alcanzo_objetivo = (not np.isnan(target_price)) and (close[i] >= target_price)
                fin_sesion = (day_arr[i] == entry_day) and (hour_arr[i] >= EUROPEAN_CLOSE_HOUR)
                fin_holding = (i - entry_bar) >= hold_bars
                if alcanzo_objetivo or fin_sesion or fin_holding:
                    exits[i] = True
                    in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits