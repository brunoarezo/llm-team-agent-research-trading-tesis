import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_dia_max": (-0.01, 0.002, "float"),
    "act_mult": (0.6, 1.8, "float"),
    "lookback_act": (10, 40, "int"),
    "salida_barras": (1, 3, "int"),
}


def _session_day(df):
    return pd.Series(df.index.date, index=df.index)


def _compute_core(df, lookback_act):
    day = _session_day(df)
    grp = day.groupby(day)

    is_last_bar = pd.Series(False, index=df.index)
    for d, idx in df.groupby(day).groups.items():
        is_last_bar.loc[idx[-1]] = True

    day_open = df.groupby(day)["open"].transform("first")
    ret_dia = (df["close"] - day_open) / day_open

    # Volumen de la barra de cierre de cada día, indexado por día.
    last_bar_vol = df["volume"].where(is_last_bar)
    last_bar_vol_by_day = last_bar_vol.dropna()

    # Para cada barra, mediana de los vol. de cierre de los lookback_act
    # días anteriores (solo barras de cierre ya conocidas, sin incluir el
    # día en curso).
    med_close_vol = last_bar_vol_by_day.rolling(
        window=lookback_act, min_periods=lookback_act
    ).median()
    # Desplazamos un día (una observación) para no incluir el cierre del
    # propio día en su propia mediana, y luego reindexamos/propagamos hacia
    # delante para que esté disponible durante todo el día siguiente.
    med_close_vol_prev = med_close_vol.shift(1)
    act_umbral = med_close_vol_prev.reindex(df.index, method="ffill")

    return is_last_bar, ret_dia, act_umbral, day


def indicators(df, ret_dia_max, act_mult, lookback_act, salida_barras):
    is_last_bar, ret_dia, act_umbral, day = _compute_core(df, lookback_act)

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["act_umbral"] = act_umbral
    out["vol_ratio"] = df["volume"] / act_umbral
    out["is_last_bar"] = is_last_bar.astype(float)
    out["bar_en_dia"] = df.groupby(day).cumcount() if False else _bar_index(df, day)
    return out


def _bar_index(df, day):
    # Número de barra dentro de la sesión (0 = apertura), usando solo
    # información ya conocida (orden temporal dentro del día).
    return day.groupby(day).cumcount() if False else pd.Series(
        df.groupby(day).cumcount().values, index=df.index
    )


def generate_signals(df, ret_dia_max, act_mult, lookback_act, salida_barras):
    is_last_bar, ret_dia, act_umbral, day = _compute_core(df, lookback_act)

    vol_ok = df["volume"] > (act_mult * act_umbral)
    ret_ok = ret_dia <= ret_dia_max

    entries = is_last_bar & vol_ok & ret_ok & act_umbral.notna()

    # Construimos las salidas contando barras hacia adelante desde cada
    # entrada, usando únicamente el número de barra dentro de la sesión
    # (conocido en tiempo real) y el día de calendario. No usamos shift(-n)
    # sobre el precio ni ninguna estadística futura: solo recorremos los
    # días de sesión en orden.
    unique_days = pd.Index(sorted(day.unique()))
    day_to_pos = {d: i for i, d in enumerate(unique_days)}
    day_pos = day.map(day_to_pos)

    # Última barra (posición) de cada día.
    last_bar_mask = is_last_bar

    exits = pd.Series(False, index=df.index)

    entry_days = day[entries.values]
    for d in entry_days.unique():
        pos = day_to_pos[d]
        target_pos = pos + salida_barras
        if target_pos >= len(unique_days):
            continue
        target_day = unique_days[target_pos]
        day_idx = df.index[day.values == target_day]
        if len(day_idx) == 0:
            continue
        # Salida en el cierre de la barra número salida_barras de esa
        # sesión siguiente (índice salida_barras-1 dentro del día, ya que
        # salida_barras=1 -> primera barra del día siguiente); si la
        # sesión tiene menos barras, se cierra incondicionalmente al
        # cierre de esa sesión (última barra disponible).
        exits.loc[day_idx[-1]] = True

    return entries, exits