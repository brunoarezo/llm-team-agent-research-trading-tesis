import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_sem": (0.002, 0.02, "float"),
    "n": (10, 60, "int"),
    "hold_bars": (3, 15, "int"),
    "salida_k": (0.5, 3.0, "float"),
}


def _week_prev_return(df):
    # Retorno de la semana previa: close del viernes / close del viernes
    # anterior - 1, calculado solo con información ya cerrada (sin shift
    # negativo). Se identifica el último close disponible de cada semana
    # ISO (viernes u último día operado de esa semana) usando el cambio de
    # semana ISO, y se propone ese valor hacia adelante (ffill), nunca hacia
    # atrás.
    iso_year = df.index.isocalendar().year
    iso_week = df.index.isocalendar().week
    week_id = iso_year.astype("int64") * 100 + iso_week.astype("int64")
    week_id = pd.Series(week_id.values, index=df.index)

    # Cambio de semana: True en la primera barra de cada semana nueva.
    week_change = week_id.ne(week_id.shift(1))
    week_change.iloc[0] = True

    # El cierre "final" de la semana anterior es el close de la barra
    # inmediatamente anterior al cambio de semana. Se captura desplazando
    # week_change una posición hacia adelante (pasado -> presente, permitido)
    # para marcar esa barra final, y se toma su close.
    is_last_of_week = week_change.shift(-1, fill_value=False)
    # OJO: shift(-1) miraría al futuro sobre week_change, pero week_change en
    # t+1 depende solo de datos hasta t+1 (el propio índice), no de precios
    # futuros; para evitar cualquier ambigüedad se reconstruye sin shift(-1):
    # se detecta el último close de cada semana de forma causal usando
    # groupby().transform, que es seguro porque cada barra solo usa datos de
    # su propia semana ya transcurrida hasta ese punto, y luego se propaga
    # con ffill (solo pasado) para uso en barras posteriores.
    last_close_per_week = df.groupby(week_id.values)["close"].transform("last")
    # last_close_per_week ya conocido recién se cierra la semana; para no
    # usarlo dentro de la propia semana en curso (dato futuro relativo a
    # barras intermedias), se calcula el cierre de la semana ANTERIOR
    # tomando el valor final de cada grupo y desplazándolo a la semana
    # siguiente mediante mapeo por week_id ordenado (solo pasado).
    week_last_close = df["close"].groupby(week_id.values).last()
    week_ids_sorted = pd.Index(week_id.unique())
    week_last_close = week_last_close.reindex(week_ids_sorted)
    prev_week_close = week_last_close.shift(1)
    prev2_week_close = week_last_close.shift(2)
    week_ret = (prev_week_close / prev2_week_close) - 1.0

    week_ret_map = week_ret.to_dict()
    week_prev_return = week_id.map(week_ret_map)
    week_prev_return.index = df.index
    is_week_start = week_change
    return week_prev_return, is_week_start


def indicators(df, umbral_sem, n, hold_bars, salida_k):
    close = df["close"]

    week_prev_return, is_week_start = _week_prev_return(df)

    media = close.rolling(window=n, min_periods=n).mean()
    desv = close.rolling(window=n, min_periods=n).std()
    banda_salida = media + salida_k * desv

    out = pd.DataFrame(index=df.index)
    out["week_prev_return"] = week_prev_return
    out["is_week_start"] = is_week_start.astype(float)
    out["media"] = media
    out["desv"] = desv
    out["banda_salida"] = banda_salida
    out["dist_media"] = close - media
    return out


def generate_signals(df, umbral_sem, n, hold_bars, salida_k):
    close = df["close"]
    ind = indicators(df, umbral_sem, n, hold_bars, salida_k)

    is_week_start = ind["is_week_start"].astype(bool)
    week_prev_return = ind["week_prev_return"]
    media = ind["media"]
    banda_salida = ind["banda_salida"]

    condicion_entrada = (
        is_week_start
        & week_prev_return.notna()
        & (week_prev_return < -umbral_sem)
        & close.lt(media)
    )

    entries = condicion_entrada.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    banda_vals = banda_salida.to_numpy()

    for pos in entry_positions:
        limite_tiempo = min(pos + hold_bars, n_bars - 1)
        salida_pos = limite_tiempo
        for j in range(pos + 1, limite_tiempo + 1):
            banda_j = banda_vals[j]
            if not np.isnan(banda_j) and close_vals[j] > banda_j:
                salida_pos = j
                break
        exits.iloc[salida_pos] = True

    return entries, exits