import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ws": (0.3, 2.5, "float"),
    "sma_largo": (20, 120, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_sigma": (0.5, 4.0, "float"),
    "vent_vol": (20, 100, "int"),
}


def indicators(df, umbral_ws, sma_largo, hold_bars, tp_sigma, vent_vol):
    close = df["close"]
    ret = close.pct_change()

    is_monday = (df.index.dayofweek == 0)
    # primera barra del lunes: lunes y la barra anterior no es lunes
    first_monday_bar = is_monday & (~is_monday.shift(1).fillna(False).infer_objects(copy=False))
    first_monday_bar = pd.Series(first_monday_bar, index=df.index)

    is_sunday = (df.index.dayofweek == 6)
    is_friday = (df.index.dayofweek == 4)

    # cierre del viernes: último close conocido de un viernes, propagado hacia adelante
    friday_close = close.where(is_friday).ffill()
    # cierre de la última barra del domingo: último close conocido de un domingo, propagado
    sunday_close = close.where(is_sunday).ffill()

    # retorno acumulado del fin de semana (viernes close -> domingo close), todo cerrado,
    # tomado en la barra actual (se usará solo en la primera barra del lunes)
    weekend_ret = (sunday_close - friday_close) / friday_close

    # volatilidad de referencia: desviación típica del retorno por barra sobre vent_vol barras,
    # usando solo datos hasta la barra anterior (shift(1)) para no mirar la barra actual
    vol_ret = ret.rolling(vent_vol, min_periods=vent_vol).std().shift(1)

    # desviación típica del retorno acumulado de igual número de barras que el fin de semana
    # (aprox: escalado por raíz del número de barras del fin de semana, calculado dinámicamente
    # por barras entre el close del viernes y el close del domingo, como referencia simplificada
    # usamos un conteo fijo aproximado de barras por fin de semana en 4h: viernes noche->domingo
    # noche ~ 12 barras de 4h, pero lo calculamos de forma robusta sin mirar el futuro)
    bars_since_friday = pd.Series(np.nan, index=df.index)
    counter = 0
    last_was_friday_or_later_in_weekend = False
    counts = []
    cnt = 0
    for d in df.index.dayofweek:
        if d == 4:  # viernes: reinicia conteo
            cnt = 0
        elif d in (5, 6):  # sabado/domingo: acumula
            cnt += 1
        counts.append(cnt)
    n_weekend_bars = pd.Series(counts, index=df.index).replace(0, np.nan)

    vol_scaled = vol_ret * np.sqrt(n_weekend_bars)

    weekend_z = weekend_ret / vol_scaled

    sma = close.rolling(sma_largo, min_periods=sma_largo).mean()

    cum_ret_since_entry_proxy = ret.rolling(hold_bars, min_periods=1).sum()

    out = pd.DataFrame(
        {
            "ret": ret,
            "weekend_ret": weekend_ret,
            "vol_scaled": vol_scaled,
            "weekend_z": weekend_z,
            "sma": sma,
            "first_monday_bar": first_monday_bar.astype(float),
            "vol_ret": vol_ret,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_ws, sma_largo, hold_bars, tp_sigma, vent_vol):
    ind = indicators(df, umbral_ws, sma_largo, hold_bars, tp_sigma, vent_vol)
    close = df["close"]

    first_monday_bar = ind["first_monday_bar"].astype(bool)
    weekend_z = ind["weekend_z"]
    sma = ind["sma"]
    vol_ret = ind["vol_ret"]

    cond_weekend_negative = weekend_z < -umbral_ws
    cond_trend = close > sma

    entries = (
        first_monday_bar
        & cond_weekend_negative
        & cond_trend
        & weekend_z.notna()
        & sma.notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    vol_vals = vol_ret.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        limit = min(i + hold_bars, n - 1)
        exit_pos = limit  # por defecto: cierre por tiempo
        for j in range(i + 1, limit + 1):
            v = vol_vals[j]
            if np.isnan(v) or v == 0:
                continue
            cum_ret = (close_vals[j] - entry_price) / entry_price
            if cum_ret > tp_sigma * v:
                exit_pos = j
                break
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits