import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "desc": (0.0, 0.05, "float"),      # descuento mínimo del lunes frente a la media del fin de semana
    "ma_filtro": (5, 60, "int"),       # periodo de la media móvil de filtro (evita comprar en colapso)
    "n_bar": (1, 24, "int"),           # número de barra de la sesión del lunes en la que se evalúa la entrada
    "hold": (4, 72, "int"),            # barras máximas en posición antes de salir por tiempo
}


def _build_weekend_ref(df):
    """
    Para cada bloque sábado+domingo ya cerrado, calcula la media de cierres
    de ese bloque y la asigna (vía forward-fill) a todas las barras desde el
    primer bar del lunes siguiente en adelante, hasta que el próximo fin de
    semana la reemplace. No usa información posterior a la barra actual:
    la media de un fin de semana sólo se usa a partir del lunes, cuando ese
    fin de semana ya está completamente cerrado.
    """
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    date_norm = idx.normalize()

    is_sat = dow == 5
    is_sun = dow == 6
    is_mon = dow == 0

    # clave de fin de semana: el sábado se queda con su propia fecha,
    # el domingo se asigna a la fecha del sábado anterior (fecha - 1 día)
    weekend_key = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
    weekend_key[is_sat] = date_norm[is_sat]
    weekend_key[is_sun] = date_norm[is_sun] - pd.Timedelta(days=1)

    weekend_mask = is_sat | is_sun
    closes = pd.Series(df["close"].values, index=idx)

    if weekend_mask.any():
        means_by_key = closes[weekend_mask].groupby(weekend_key[weekend_mask]).mean()
    else:
        means_by_key = pd.Series(dtype=float)

    # para cada barra del lunes, la clave del fin de semana que la precede
    # es su propia fecha menos 2 días (sábado de ese fin de semana)
    monday_lookup_key = date_norm - pd.Timedelta(days=2)

    ref_on_monday = pd.Series(np.nan, index=idx)
    if len(means_by_key) > 0:
        mapped = monday_lookup_key.map(means_by_key)
        ref_on_monday[is_mon] = mapped[is_mon]

    ref_full = ref_on_monday.ffill()

    # número de barra dentro de la sesión del lunes, contado desde la 1a barra del lunes UTC
    n_bar_series = pd.Series(np.nan, index=idx)
    if is_mon.any():
        mon_dates = date_norm[is_mon]
        cum = closes[is_mon].groupby(mon_dates).cumcount() + 1
        n_bar_series[is_mon] = cum.values

    return ref_full, n_bar_series, is_mon


def indicators(df, desc, ma_filtro, n_bar, hold):
    close = df["close"]

    ref_full, n_bar_series, is_mon = _build_weekend_ref(df)
    ma_filter = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()
    discount_level = ref_full * (1.0 - desc)
    discount_ratio = (close / ref_full) - 1.0

    out = pd.DataFrame(index=df.index)
    out["ref_weekend"] = ref_full
    out["discount_level"] = discount_level
    out["discount_ratio"] = discount_ratio
    out["ma_filter"] = ma_filter
    out["n_bar_monday"] = n_bar_series
    out["is_monday"] = is_mon.astype(float)
    return out


def generate_signals(df, desc, ma_filtro, n_bar, hold):
    close = df["close"]
    ind = indicators(df, desc, ma_filtro, n_bar, hold)

    ref_full = ind["ref_weekend"]
    ma_filter = ind["ma_filter"]
    n_bar_series = ind["n_bar_monday"]

    valid = ref_full.notna() & ma_filter.notna() & n_bar_series.notna()

    entries = (
        valid
        & (n_bar_series == n_bar)
        & (close < ref_full * (1.0 - desc))
        & (close > ma_filter)
    )
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_position = 0
    entry_ref_value = np.nan

    close_vals = close.values
    ref_vals = ref_full.values
    entries_vals = entries.values
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                bars_in_position = 0
                entry_ref_value = ref_vals[i]
            continue

        bars_in_position += 1
        recovered = (not math.isnan(entry_ref_value)) and (close_vals[i] >= entry_ref_value)
        if bars_in_position >= hold or recovered:
            exits_vals[i] = True
            in_position = False
            entry_ref_value = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits