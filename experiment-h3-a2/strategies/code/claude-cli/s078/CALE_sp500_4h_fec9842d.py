import pandas as pd
import numpy as np

PARAM_SPACE = {
    "min_caida": (0.3, 2.0, "float"),
    "vol_n": (8, 40, "int"),
    "hold_bars": (2, 15, "int"),
    "tp_atr": (0.5, 3.0, "float"),
    "atr_n": (10, 30, "int"),
}


def _weekly_prev_return(df):
    # Retorno semanal de la semana previa COMPLETA (viernes vs viernes anterior),
    # asignado sin look-ahead: solo se conoce una vez cerrada esa semana previa.
    week_id = df.index.isocalendar().year.astype(str) + "-" + df.index.isocalendar().week.astype(str)
    week_id = pd.Series(week_id.values, index=df.index)

    # cierre de cada barra, y último cierre observado por semana (se actualiza a medida
    # que avanza la semana; solo es "final" cuando cambia el week_id)
    close = df["close"]

    # Detectar el cambio de semana: la primera barra de cada semana
    is_new_week = week_id.ne(week_id.shift(1))
    is_new_week.iloc[0] = True

    # Cierre de la última barra de la semana anterior = el close justo antes de
    # que empiece una nueva semana. Lo propagamos hacia adelante (ffill), que
    # usa solo información pasada.
    last_close_prev_bar = close.where(is_new_week.shift(-1).fillna(False).astype(bool))
    # el shift(-1) de arriba mira si la SIGUIENTE barra es nueva semana, lo cual
    # depende de una etiqueta ya conocida en el índice (no del futuro del precio),
    # pero para evitar cualquier ambigüedad de look-ahead lo reconstruimos distinto:
    # marcamos el cierre de cada barra como "cierre final de semana X" solo cuando
    # observamos que la semana cambió en la barra siguiente. Como eso requiere ver
    # la barra siguiente, en su lugar usamos un enfoque estrictamente causal:
    # guardamos el último close visto por semana y lo leemos on the fly.

    last_close_per_week = close.groupby(week_id).transform("last")
    # last_close_per_week en la barra t usa datos de TODA la semana de t (incluye
    # futuro dentro de la semana en curso) -> NO USAR directamente para la semana actual.
    # Solo es seguro usarlo para semanas YA cerradas, es decir, para semanas
    # estrictamente anteriores a la semana de la barra actual.

    # Construimos la serie de "cierre final de la semana anterior" evaluada en cada
    # barra: dado que solo se necesita en la primera barra de cada semana (entrada),
    # y en ese momento la semana anterior completa ya transcurrió en el pasado,
    # es seguro tomar el último close por semana y desplazarlo por semana (no por barra).
    weekly_last = close.groupby(week_id).last()
    week_order = pd.Index(pd.unique(week_id))
    weekly_last = weekly_last.reindex(week_order)
    weekly_ret = weekly_last.pct_change()

    # semana previa completa = la semana anterior a la semana ACTUAL de cada barra
    ret_prev_week_by_week = weekly_ret.shift(1)
    ret_prev_week = week_id.map(ret_prev_week_by_week)

    return ret_prev_week, is_new_week


def indicators(df, min_caida, vol_n, hold_bars, tp_atr, atr_n):
    ret_prev_week, is_new_week = _weekly_prev_return(df)

    # volatilidad de retornos semanales (usando solo semanas ya cerradas, con shift)
    week_id = df.index.isocalendar().year.astype(str) + "-" + df.index.isocalendar().week.astype(str)
    week_id = pd.Series(week_id.values, index=df.index)
    weekly_last = df["close"].groupby(week_id).last()
    week_order = pd.Index(pd.unique(week_id))
    weekly_last = weekly_last.reindex(week_order)
    weekly_ret = weekly_last.pct_change()
    weekly_vol = weekly_ret.rolling(int(vol_n)).std()
    # la vol usada en la barra de entrada debe basarse en semanas cerradas antes
    # de la semana previa, así que desplazamos un paso adicional
    weekly_vol_avail = weekly_vol.shift(1)
    vol_prev_week = week_id.map(weekly_vol_avail)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(int(atr_n)).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_prev_week"] = ret_prev_week
    out["vol_prev_week"] = vol_prev_week
    out["is_week_start"] = is_new_week.astype(float)
    out["atr"] = atr
    out["caida_umbral"] = -min_caida * vol_prev_week
    return out


def generate_signals(df, min_caida, vol_n, hold_bars, tp_atr, atr_n):
    ind = indicators(df, min_caida, vol_n, hold_bars, tp_atr, atr_n)

    is_week_start = ind["is_week_start"].astype(bool)
    ret_prev_week = ind["ret_prev_week"]
    vol_prev_week = ind["vol_prev_week"]
    atr = ind["atr"]

    condicion_caida = (ret_prev_week < 0) & (ret_prev_week.abs() > (min_caida * vol_prev_week))
    entries = is_week_start & condicion_caida & vol_prev_week.notna() & ret_prev_week.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]

    entry_idx = np.flatnonzero(entries.values)
    hold_bars_i = int(hold_bars)

    for i in entry_idx:
        entry_price = close.iloc[i]
        atr_entry = atr.iloc[i]
        if pd.isna(atr_entry):
            atr_entry = 0.0
        tp_price = entry_price + tp_atr * atr_entry

        limit = min(i + hold_bars_i, n - 1)
        exit_pos = limit  # por defecto, salida por tiempo

        for j in range(i + 1, limit + 1):
            if close.iloc[j] >= tp_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits