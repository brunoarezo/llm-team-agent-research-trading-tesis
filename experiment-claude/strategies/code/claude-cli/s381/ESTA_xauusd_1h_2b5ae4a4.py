import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio_eu": (2, 8, "int"),
    "hora_entrada": (9, 15, "int"),
    "hora_salida": (15, 22, "int"),
    "n_atr": (5, 30, "int"),
    "k_umbral": (0.1, 2.0, "float"),
}


def _session_return(df, hora_inicio_eu, hora_entrada):
    # Retorno de la ventana europea ya cerrada: desde la barra de
    # hora_inicio_eu hasta la barra inmediatamente anterior a hora_entrada,
    # ambas cerradas en el momento de evaluar (día actual).
    idx = df.index
    hour = idx.hour
    date = idx.normalize()

    close = df["close"]

    # Close de la barra justo antes de hora_entrada (última barra europea)
    is_pre_entry = hour == ((hora_entrada - 1) % 24)
    # Close de la última barra ANTES de hora_inicio_eu (para medir retorno
    # desde el open de la ventana europea, usamos el cierre de la barra
    # previa a hora_inicio_eu como referencia "antes de abrir Europa")
    is_pre_eu_start = hour == ((hora_inicio_eu - 1) % 24)

    pre_entry_close = close.where(is_pre_entry)
    pre_eu_close = close.where(is_pre_eu_start)

    df_tmp = pd.DataFrame({
        "date": date,
        "pre_entry_close": pre_entry_close,
        "pre_eu_close": pre_eu_close,
    }, index=idx)

    # Para cada día, tomar el único valor no-nulo de cada serie (si existe)
    grp = df_tmp.groupby("date")
    pre_entry_by_day = grp["pre_entry_close"].transform(
        lambda s: s.ffill().iloc[-1] if s.notna().any() else np.nan
    )
    pre_eu_by_day = grp["pre_eu_close"].transform(
        lambda s: s.ffill().iloc[-1] if s.notna().any() else np.nan
    )

    # Retorno europeo = (close justo antes de hora_entrada) / (close justo
    # antes de hora_inicio_eu) - 1, calculado por día, SOLO visible una vez
    # que la barra pre_entry ya cerró (se usa vía ffill más abajo).
    eu_ret = pre_entry_by_day / pre_eu_by_day - 1.0

    # Esta serie "eu_ret" tiene el mismo valor repetido para todas las barras
    # del día (porque se calculó con transform sobre el grupo completo del
    # día), lo que filtraría información futura dentro del propio día si se
    # usara directamente antes de que la barra pre_entry exista. Por eso se
    # reconstruye de forma que solo esté disponible DESDE la barra
    # hora_entrada en adelante: se pone NaN antes de esa hora y se mantiene
    # el valor fijo desde ahí (ffill), nunca hacia atrás.
    only_from_entry = eu_ret.where(hour >= hora_entrada)
    eu_ret_safe = only_from_entry.groupby(date).ffill()

    return eu_ret_safe


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, hora_inicio_eu, hora_entrada, hora_salida, n_atr, k_umbral):
    eu_ret = _session_return(df, hora_inicio_eu, hora_entrada)
    atr = _atr(df, n_atr)
    atr_pct = atr / df["close"]

    umbral_val = k_umbral * atr_pct

    out = pd.DataFrame(index=df.index)
    out["eu_ret"] = eu_ret
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["umbral_val"] = umbral_val
    out["debilidad_eu"] = (-eu_ret) > umbral_val
    return out


def generate_signals(df, hora_inicio_eu, hora_entrada, hora_salida, n_atr, k_umbral):
    ind = indicators(df, hora_inicio_eu, hora_entrada, hora_salida, n_atr, k_umbral)

    idx = df.index
    hour = idx.hour
    date = idx.normalize()
    is_weekday = idx.weekday < 5

    eu_ret = ind["eu_ret"]
    umbral_val = ind["umbral_val"]

    debilidad_eu = (-eu_ret) > umbral_val
    debilidad_eu = debilidad_eu.fillna(False)

    is_entry_hour = (hour == hora_entrada)
    entries = is_entry_hour & debilidad_eu & is_weekday & eu_ret.notna()
    entries = entries.fillna(False)

    # Salida: hora fija hora_salida; si no existe esa barra en el día,
    # salida en la última barra disponible de ese día.
    is_exit_hour = (hour == hora_salida)

    df_tmp = pd.DataFrame({"date": date, "is_exit_hour": is_exit_hour}, index=idx)
    has_exit_hour_in_day = df_tmp.groupby("date")["is_exit_hour"].transform("any")

    # Última barra del día (por posición), usada como fallback.
    last_bar_of_day = pd.Series(False, index=idx)
    day_groups = pd.Series(date, index=idx).groupby(date)
    last_positions = day_groups.apply(lambda s: s.index[-1])
    last_bar_of_day.loc[last_positions.values] = True

    exits = is_exit_hour | (last_bar_of_day & (~has_exit_hour_in_day))
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits