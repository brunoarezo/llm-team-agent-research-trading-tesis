import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.001, 0.02, "float"),
    "hold_bars": (2, 6, "int"),
    "take_atr": (0.5, 3.0, "float"),
    "atr_periodo": (5, 30, "int"),
}


def indicators(df, umbral_ret, hold_bars, take_atr, atr_periodo):
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)

    # Retorno diario cierre-a-cierre usando el último close de cada día
    daily_close = df["close"].groupby(idx.date).last()
    daily_close.index = pd.to_datetime(daily_close.index)
    daily_ret = daily_close.pct_change()

    # Mapear el retorno del día calendario anterior a cada barra intradía
    bar_date = pd.Series(pd.to_datetime(idx.date), index=idx)
    prev_daily_ret = daily_ret.reindex(bar_date.values - pd.Timedelta(days=1))
    prev_daily_ret.index = idx
    # Es el retorno del "día anterior" al de la barra actual; para barras del
    # miércoles esto corresponde al retorno del martes completo (cierre-cierre),
    # ya cerrado y conocido de antemano.
    ret_dia_previo = prev_daily_ret.fillna(0.0)

    # True range y ATR (usando solo datos hasta la barra actual)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()
    # ATR conocido en la barra previa a la entrada (se usará shiftado por 1)
    atr_prev = atr.shift(1)

    # Primera barra de la sesión americana del miércoles: primera barra de
    # cada día miércoles en los datos (asume 2h y sesión ya filtrada/continua).
    is_wednesday = weekday == 2
    first_bar_of_day = bar_date.values != np.roll(bar_date.values, 1)
    first_bar_of_day[0] = True
    es_entrada_miercoles = is_wednesday & pd.Series(first_bar_of_day, index=idx)

    out = pd.DataFrame(index=idx)
    out["ret_dia_previo"] = ret_dia_previo
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["es_entrada_miercoles"] = es_entrada_miercoles.astype(float)
    out["tr"] = tr
    return out


def generate_signals(df, umbral_ret, hold_bars, take_atr, atr_periodo):
    ind = indicators(df, umbral_ret, hold_bars, take_atr, atr_periodo)
    idx = df.index

    cond_martes_negativo = ind["ret_dia_previo"] < -umbral_ret
    señal_entrada = (ind["es_entrada_miercoles"] > 0.5) & cond_martes_negativo

    entries = señal_entrada.fillna(False)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(idx)
    close = df["close"].to_numpy()
    atr_prev_arr = ind["atr_prev"].to_numpy()

    exit_positions = []
    for pos in entry_positions:
        entry_price = close[pos]
        atr_ref = atr_prev_arr[pos]
        take_level = (
            entry_price + take_atr * atr_ref if not np.isnan(atr_ref) else np.inf
        )

        limite_tiempo = min(pos + hold_bars, n - 1)
        exit_pos = limite_tiempo
        # Buscar salida anticipada por take-profit basado en ATR
        for j in range(pos + 1, limite_tiempo + 1):
            if close[j] >= take_level:
                exit_pos = j
                break
        exit_positions.append(exit_pos)

    for p in exit_positions:
        exits.iloc[p] = True

    return entries, exits