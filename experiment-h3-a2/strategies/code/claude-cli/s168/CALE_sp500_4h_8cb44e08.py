import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),             # periodo de la media que confirma tendencia el viernes previo
    "hold_max": (5, 40, "int"),          # barras 4h máximas en posición desde la entrada
    "entradas_por_semana": (1, 2, "int"),# 1 = solo lunes, 2 = añade entrada el miércoles
}


def _expiry_week_flags(df):
    """
    Calcula, para cada barra, si su fecha cae en la semana natural
    (lunes-viernes) que contiene el tercer viernes del mes de esa barra.
    Es un cálculo puramente calendario a partir de la propia fecha de la
    barra (año/mes), no depende de otras barras ni del futuro.
    """
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=df.index)  # lunes=0 ... domingo=6

    # inicio de semana (lunes) de la propia barra
    week_start = idx.normalize() - pd.to_timedelta(idx.dayofweek, unit="D")

    # tercer viernes del mes al que pertenece cada barra (determinista)
    month_start = idx.to_period("M").to_timestamp()
    first_friday_offset = (4 - month_start.dayofweek) % 7
    first_friday = month_start + pd.to_timedelta(first_friday_offset, unit="D")
    third_friday = first_friday + pd.to_timedelta(14, unit="D")
    expiry_week_monday = third_friday - pd.to_timedelta(third_friday.dayofweek, unit="D")

    is_expiry_week = pd.Series(week_start.values == expiry_week_monday.values, index=df.index)

    return dow, is_expiry_week


def indicators(df, ma_n, hold_max, entradas_por_semana):
    close = df["close"]

    # media móvil causal usada como filtro de confirmación
    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    dow, is_expiry_week = _expiry_week_flags(df)

    # último cierre/SMA conocidos de un viernes, propagados hacia adelante
    # (ffill es causal: solo repite el último valor YA observado, nunca uno futuro)
    friday_mask = dow == 4
    friday_close_ffill = close.where(friday_mask).ffill()
    friday_sma_ffill = sma.where(friday_mask).ffill()

    filter_confirm = (friday_close_ffill > friday_sma_ffill).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["dow"] = dow
    out["is_expiry_week"] = is_expiry_week.astype(int)
    out["friday_close_ffill"] = friday_close_ffill
    out["friday_sma_ffill"] = friday_sma_ffill
    out["filter_confirm"] = filter_confirm.astype(int)
    return out


def generate_signals(df, ma_n, hold_max, entradas_por_semana):
    ind = indicators(df, ma_n, hold_max, entradas_por_semana)
    dow = ind["dow"]
    is_expiry_week = ind["is_expiry_week"].astype(bool)
    filter_confirm = ind["filter_confirm"].astype(bool)

    # primera barra 4h de cada día natural (usa solo la barra anterior, es causal)
    date_only = pd.Series(df.index.normalize(), index=df.index)
    is_first_of_day = date_only.ne(date_only.shift(1))

    entry_monday = is_expiry_week & (dow == 0) & is_first_of_day & filter_confirm
    entry_wednesday = (
        is_expiry_week
        & (dow == 2)
        & is_first_of_day
        & filter_confirm
        & (entradas_por_semana >= 2)
    )

    entries = (entry_monday | entry_wednesday).fillna(False).astype(bool)

    # barras transcurridas desde la última entrada (solo mira hacia atrás:
    # ffill del índice de la última entrada True)
    pos = np.arange(len(df))
    entry_pos_raw = pd.Series(np.where(entries.values, pos, np.nan), index=df.index)
    entry_pos = entry_pos_raw.ffill()
    has_open_ref = entry_pos.notna()
    bars_since_entry = pos - entry_pos.values

    exit_holdmax = has_open_ref & (bars_since_entry >= hold_max)

    # salida de calendario: primera barra que YA no pertenece a la semana de
    # vencimiento tras una barra que sí pertenecía (comparación solo con la
    # barra anterior -> causal). Como no hay barras de fin de semana, esta
    # barra es la primera disponible tras el cierre del viernes de vencimiento.
    exit_calendar = (~is_expiry_week) & is_expiry_week.shift(1, fill_value=False)

    exits = (exit_holdmax | exit_calendar).fillna(False).astype(bool)

    return entries, exits