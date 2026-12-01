import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 40, "int"),          # ventana (en sesiones) del ATR diario
    "ret_umbral_atr": (0.2, 1.5, "float"),   # umbral del retorno de 2h, en múltiplos de ATR diario
    "vol_mult": (1.0, 2.0, "float"),         # exigencia de volumen sobre la mediana de 20 sesiones
    "cap_umbral_atr": (1.5, 5.0, "float"),   # umbral de exclusión por capitulación, en múltiplos de ATR diario
    "stop_atr_mult": (0.5, 2.0, "float"),    # distancia del stop, en múltiplos de ATR diario
}


def _session_masks(idx):
    # Se aceptan las dos convenciones de timestamp habituales (apertura o cierre de barra)
    # para localizar, sin usar información futura, la última barra de la sesión de contado
    # (15:30-16:00 NY) y la primera barra de la sesión siguiente (9:30-10:00 NY).
    hour = idx.hour
    minute = idx.minute
    is_last_bar = ((hour == 15) & (minute == 30)) | ((hour == 16) & (minute == 0))
    is_first_bar = ((hour == 9) & (minute == 30)) | ((hour == 10) & (minute == 0))
    return is_last_bar, is_first_bar


def indicators(df, atr_periodo, ret_umbral_atr, vol_mult, cap_umbral_atr, stop_atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    dates = pd.Series(df.index.date, index=df.index)

    # --- Agregados por sesión (día) ---
    daily_high = high.groupby(dates).max()
    daily_low = low.groupby(dates).min()
    daily_close = close.groupby(dates).last()
    daily_open = df["open"].groupby(dates).first()

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily_price = tr.rolling(atr_periodo, min_periods=max(3, atr_periodo // 2)).mean()
    # Se retrasa un día completo: en cualquier barra del día D solo se conoce el ATR
    # calculado con sesiones ya cerradas hasta D-1 (evita usar el rango del propio día D).
    atr_daily_price_lag = atr_daily_price.shift(1)

    atr_price = dates.map(atr_daily_price_lag)
    atr_frac = atr_price / close

    # El open del propio día D es conocido desde su primera barra: no hay fuga de información.
    day_open_today = dates.map(daily_open)
    day_return_frac = (close - day_open_today) / day_open_today

    # Retorno de las últimas 2 horas (4 barras de 30 min), solo con datos pasados.
    ret_2h = close.pct_change(4)

    # Volumen acumulado de las últimas 4 barras y su mediana histórica en el mismo tramo horario.
    vol4 = volume.rolling(4).sum()

    is_last_bar, is_first_bar = _session_masks(df.index)
    vol4_last_bar_only = vol4.where(is_last_bar)
    vol4_daily = vol4_last_bar_only.groupby(dates).max()
    # Mediana de las 20 sesiones ANTERIORES (shift(1) antes del rolling): nunca incluye el día actual.
    vol4_daily_median20 = vol4_daily.shift(1).rolling(20, min_periods=10).median()
    vol4_median20 = dates.map(vol4_daily_median20)

    out = pd.DataFrame(index=df.index)
    out["ret_2h"] = ret_2h
    out["atr_price"] = atr_price
    out["atr_frac"] = atr_frac
    out["day_return_frac"] = day_return_frac
    out["vol4"] = vol4
    out["vol4_median20"] = vol4_median20
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, atr_periodo, ret_umbral_atr, vol_mult, cap_umbral_atr, stop_atr_mult):
    ind = indicators(df, atr_periodo, ret_umbral_atr, vol_mult, cap_umbral_atr, stop_atr_mult)

    close = df["close"]
    low = df["low"]

    is_last_bar = ind["is_last_bar"] > 0.5
    is_first_bar = ind["is_first_bar"] > 0.5

    # (a) venta forzada reciente: retorno de 2h suficientemente negativo frente al ATR diario.
    cond_a = ind["ret_2h"] < (-ret_umbral_atr * ind["atr_frac"])
    # (b) confirmación de flujo real: volumen de esas 4 barras por encima de su mediana histórica.
    cond_b = ind["vol4"] > (vol_mult * ind["vol4_median20"])
    # Filtro de capitulación: NO entrar si el día completo ya cayó de forma extrema.
    cond_no_capitulacion = ~(ind["day_return_frac"] < (-cap_umbral_atr * ind["atr_frac"]))

    entry_candidate = (is_last_bar & cond_a & cond_b & cond_no_capitulacion).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_price = ind["atr_price"]

    in_position = False
    stop_price = np.nan

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr_price.values
    last_bar_vals = entry_candidate.values
    first_bar_vals = is_first_bar.values

    entries_arr = entries.values
    exits_arr = exits.values

    for i in range(len(df)):
        if in_position:
            # Corte anticipado: el precio cae más de stop_atr_mult * ATR por debajo de la entrada.
            if low_vals[i] < stop_price:
                exits_arr[i] = True
                in_position = False
            elif first_bar_vals[i]:
                # Cierre programado: primera barra de la sesión estadounidense siguiente.
                exits_arr[i] = True
                in_position = False

        if (not in_position) and last_bar_vals[i]:
            a_price = atr_vals[i]
            if not np.isnan(a_price):
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                stop_price = entry_price - stop_atr_mult * a_price

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits