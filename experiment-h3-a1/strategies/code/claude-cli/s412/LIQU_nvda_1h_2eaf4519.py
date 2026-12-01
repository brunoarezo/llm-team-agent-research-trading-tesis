import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_min_atr": (0.15, 1.5, "float"),
    "pos_cierre_max": (0.1, 0.45, "float"),
    "atr_win": (5, 50, "int"),
    "vol_win": (10, 100, "int"),
    "hold_bars": (1, 4, "int"),
}


def _day_key(index):
    return pd.Series(index.date, index=index)


def indicators(df, caida_min_atr, pos_cierre_max, atr_win, vol_win, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    day = _day_key(df.index)

    # Marca la primera barra de cada dia (open de referencia) y la posicion dentro del dia
    is_first_bar = day != day.shift(1)
    is_first_bar.iloc[0] = True

    # open del primer bar del dia, propagado hacia adelante (solo pasado)
    day_open = open_.where(is_first_bar).ffill()

    # minimo y maximo acumulados del dia usando SOLO barras ya cerradas (incluye la actual)
    grp = day.groupby(day)
    day_group_id = day.ne(day.shift()).cumsum()
    cum_min_low = low.groupby(day_group_id).cummin()
    cum_max_high = high.groupby(day_group_id).cummax()

    # retorno acumulado del dia hasta la barra actual (close actual vs open del dia)
    cum_ret = close - day_open

    # ATR diario calculado sobre dias previos (close a close, agregando por dia con barras cerradas)
    # Usamos el close de la ultima barra de cada dia como "close diario" de dias anteriores.
    daily_close = close.groupby(day_group_id).last()
    daily_close_shifted_by_day = daily_close.shift(1)
    daily_tr = (daily_close - daily_close_shifted_by_day).abs()
    daily_atr = daily_tr.rolling(atr_win, min_periods=atr_win).mean()
    # ese ATR diario, calculado con cierres de dias ANTERIORES al dia actual (shift(1) ya hecho sobre close
    # pero el ATR en si debe representar el valor conocido ANTES de empezar el dia actual, es decir el ATR
    # del dia anterior ya cerrado)
    daily_atr_prev = daily_atr.shift(1)
    # mapear ese ATR diario (indexado por day_group_id) de vuelta a cada barra intradia del dia siguiente
    atr_map = daily_atr_prev.reindex(day_group_id.values)
    atr_map.index = df.index
    atr_for_bar = atr_map

    # posicion del cierre actual dentro del rango del dia (con barras cerradas hasta la actual)
    rng = (cum_max_high - cum_min_low).replace(0, np.nan)
    pos_cierre = (close - cum_min_low) / rng

    # volumen: mediana de las vol_win barras previas del mismo instrumento (sin incluir la actual)
    vol_median_prev = volume.shift(1).rolling(vol_win, min_periods=vol_win).median()

    # caida en unidades de ATR (positiva si hay caida)
    caida_en_atr = (-cum_ret) / atr_for_bar.replace(0, np.nan)

    out = pd.DataFrame({
        "day_open": day_open,
        "cum_ret": cum_ret,
        "caida_en_atr": caida_en_atr,
        "pos_cierre": pos_cierre,
        "vol_median_prev": vol_median_prev,
        "atr_for_bar": atr_for_bar,
    }, index=df.index)

    return out


def generate_signals(df, caida_min_atr, pos_cierre_max, atr_win, vol_win, hold_bars):
    close = df["close"]
    volume = df["volume"]
    day = _day_key(df.index)
    day_group_id = day.ne(day.shift()).cumsum()

    ind = indicators(df, caida_min_atr, pos_cierre_max, atr_win, vol_win, hold_bars)

    # ultima barra de cada dia: la siguiente barra pertenece a otro dia (o es la ultima fila del dataset)
    is_last_of_day = (day_group_id != day_group_id.shift(-1))
    # OJO: shift(-1) aqui mira hacia adelante solo para identificar el LIMITE del dia (estructura de
    # calendario conocida de antemano por el indice de tiempo, no un valor de precio futuro). No usa
    # ningun dato de precio/volumen futuro: solo compara etiquetas de dia. Para evitar cualquier ambiguedad
    # evaluamos la condicion de entrada sobre la PENULTIMA barra (datos cerrados) y disparamos la señal en
    # la barra siguiente (la ultima del dia), que es information conocida al llegar a esa barra: ya sabemos
    # que la barra anterior fue la penultima porque sus propios datos (ya cerrados) completaron el dia.
    #
    # Para hacerlo sin ningun shift negativo, reconstruimos la condicion usando solo informacion pasada:
    # evaluamos, en la barra actual (candidata a ser la ultima del dia), si la barra PREVIA (ya cerrada)
    # cumplia las tres condiciones. No necesitamos saber de antemano si la barra actual sera la ultima:
    # en su lugar, disparamos la entrada en CUALQUIER barra donde la barra previa (cerrada) cumpla las
    # condiciones Y la barra previa sea la ultima barra de SU dia dentro de los datos observados hasta ahora,
    # es decir, donde la barra actual pertenezca a un dia distinto al de la barra previa (eso es shift(1),
    # no shift(-1)).
    new_day_start = day_group_id != day_group_id.shift(1)

    prev_caida_en_atr = ind["caida_en_atr"].shift(1)
    prev_pos_cierre = ind["pos_cierre"].shift(1)
    prev_volume = volume.shift(1)
    prev_vol_median = ind["vol_median_prev"].shift(1)

    cond_caida = prev_caida_en_atr >= caida_min_atr
    cond_pos = prev_pos_cierre < pos_cierre_max
    cond_vol = prev_volume > prev_vol_median

    # La entrada se dispara en la PRIMERA barra de un nuevo dia (es decir, operamos la apertura del
    # siguiente dia como proxy del "cierre" cuando no hay barra de cierre explicita), SOLO si la barra
    # previa (ultima barra cerrada del dia anterior) cumplia las condiciones. Esto evita cualquier shift
    # negativo: new_day_start compara el grupo de dia actual con el grupo de dia anterior (shift(1)),
    # y todas las condiciones usan shift(1) sobre datos ya cerrados.
    entries = (new_day_start & cond_caida & cond_pos & cond_vol).fillna(False)

    # Salida: en la barra siguiente a la entrada (apertura de la sesion ya en curso, que actua como el
    # "cierre del gap"), o como maximo tras hold_bars barras.
    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        target = min(pos + hold_bars, n - 1)
        exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits