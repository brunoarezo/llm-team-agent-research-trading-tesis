import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (0.001, 0.02, "float"),
    "tercio": (0.2, 0.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def _weekly_anchor_return(df):
    # Retorno acumulado desde el cierre del viernes previo (última barra
    # de la semana ISO anterior), usando solo datos ya materializados.
    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    iso_year = df.index.isocalendar().year.values
    iso_week = df.index.isocalendar().week.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)

    close = df["close"].values
    n = len(df)
    anchor = np.full(n, np.nan)

    last_friday_close = np.nan
    last_seen_week = None

    for i in range(n):
        wk = week_id[i]
        if last_seen_week is not None and wk != last_seen_week:
            # Al cambiar de semana, el ancla vigente pasa a ser el cierre
            # de la última barra vista de la semana anterior (aprox. viernes
            # si la última barra de la semana cae en viernes; si el activo
            # cotiza fin de semana, es la última barra disponible antes del
            # cambio de semana ISO, dato ya cerrado y conocido).
            last_friday_close = close[i - 1]
        anchor[i] = last_friday_close
        last_seen_week = wk

    return anchor, dow


def indicators(df, ret_umbral, tercio, hold_bars):
    anchor, dow = _weekly_anchor_return(df)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    rng = (high - low).replace(0, np.nan)

    ret_acumulado = (close.values - anchor) / anchor
    ret_acumulado = pd.Series(ret_acumulado, index=df.index)

    pos_en_rango = (close - low) / rng  # 0 = cierre en el low, 1 = cierre en el high
    pos_en_rango = pos_en_rango.fillna(0.5)

    es_martes_o_miercoles = pd.Series(np.isin(dow, [1, 2]), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["ret_acumulado_semana"] = ret_acumulado
    out["pos_en_rango"] = pos_en_rango
    out["es_martes_o_miercoles"] = es_martes_o_miercoles
    out["umbral_ret"] = -ret_umbral
    out["umbral_pos_rango"] = tercio
    return out


def generate_signals(df, ret_umbral, tercio, hold_bars):
    ind = indicators(df, ret_umbral, tercio, hold_bars)

    dia_ok = ind["es_martes_o_miercoles"]
    semana_debil = ind["ret_acumulado_semana"] < -ret_umbral
    cierre_bajo_en_rango = ind["pos_en_rango"] < tercio

    entries = (dia_ok & semana_debil & cierre_bajo_en_rango).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"].values
    entries_idx = np.flatnonzero(entries.values)

    for i in entries_idx:
        entry_high = high[i]
        limite = min(i + hold_bars, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if high[j] > entry_high:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits