import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini_rango": (0, 6, "int"),
    "hora_fin_rango": (7, 12, "int"),
    "hold_bars": (4, 8, "int"),
    "k_rango": (0.6, 2.0, "float"),
    "k_vol": (0.6, 2.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_ini_rango, hora_fin_rango, hold_bars, k_rango, k_vol):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    in_range_window = (hour >= hora_ini_rango) & (hour < hora_fin_rango)
    in_range_window = pd.Series(in_range_window, index=idx)

    high_masked = df["high"].where(in_range_window)
    low_masked = df["low"].where(in_range_window)
    day_s = pd.Series(day, index=idx)

    # máximo/mínimo del rango nocturno, calculado por día, usando solo barras
    # dentro de la ventana. Se propaga (ffill) a las barras posteriores del
    # mismo día una vez la ventana ha cerrado, sin usar datos futuros porque
    # el groupby-cummax solo mira barras anteriores dentro del mismo día.
    grp = high_masked.groupby(day_s)
    rango_max_running = grp.cummax()
    grp_low = low_masked.groupby(day_s)
    rango_min_running = grp_low.cummin()

    rango_max = rango_max_running.ffill()
    rango_min = rango_min_running.ffill()
    # forzar que dentro de un día nuevo no arrastre el valor del día anterior
    # antes de que la ventana nocturna haya producido al menos un valor
    has_value_today = rango_max_running.notna()
    has_value_today_ffill = has_value_today.groupby(day_s).cummax()
    rango_max = rango_max.where(has_value_today_ffill)
    rango_min = rango_min.where(has_value_today_ffill)

    rango_amplitud = rango_max - rango_min

    tr = _true_range(df)
    atr100 = tr.rolling(100, min_periods=20).mean().shift(1)

    # volumen medio para la misma hora del día, de las barras anteriores
    vol_by_hour = df["volume"].groupby(hour)
    vol_media_hora = vol_by_hour.transform(lambda s: s.shift(1).expanding(min_periods=5).mean())

    ventana_operable = (hour >= hora_fin_rango)
    ventana_operable = pd.Series(ventana_operable, index=idx)

    out = pd.DataFrame(index=idx)
    out["rango_max"] = rango_max
    out["rango_min"] = rango_min
    out["rango_amplitud"] = rango_amplitud
    out["atr100"] = atr100
    out["vol_media_hora"] = vol_media_hora
    out["ventana_operable"] = ventana_operable.astype(float)
    out["ratio_amplitud"] = rango_amplitud / atr100
    out["ratio_volumen"] = df["volume"] / vol_media_hora
    return out


def generate_signals(df, hora_ini_rango, hora_fin_rango, hold_bars, k_rango, k_vol):
    ind = indicators(df, hora_ini_rango, hora_fin_rango, hold_bars, k_rango, k_vol)

    idx = df.index
    hour = idx.hour
    day = pd.Series(idx.normalize(), index=idx)

    hora_limite = min(hora_fin_rango + 6, 22)
    hora_cierre_dia = 23

    ventana_valida = (hour > hora_fin_rango) & (hour < hora_limite)
    ventana_valida = pd.Series(ventana_valida, index=idx)

    rango_valido = ind["rango_amplitud"].notna() & ind["atr100"].notna() & (
        ind["ratio_amplitud"] < k_rango
    )

    volumen_valido = ind["ratio_volumen"].notna() & (ind["ratio_volumen"] > k_vol)

    ruptura = df["close"] > ind["rango_max"]

    condicion_entrada = ventana_valida & rango_valido & volumen_valido & ruptura

    # una sola entrada por día: quedarse con la primera barra válida de cada día
    entradas = pd.Series(False, index=idx)
    ya_entrado_hoy = condicion_entrada.groupby(day).cumsum()
    primera_valida = condicion_entrada & (ya_entrado_hoy == 1)
    entradas = primera_valida.fillna(False)

    # construir salidas: hold_bars después de la entrada, o rotura del nivel,
    # o cierre forzoso de hora_cierre_dia
    n = len(idx)
    entradas_arr = entradas.to_numpy()
    close_arr = df["close"].to_numpy()
    rango_max_arr = ind["rango_max"].to_numpy()
    hour_arr = hour.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    posicion_abierta = False
    barras_en_pos = 0
    nivel_soporte = np.nan

    for i in range(n):
        if posicion_abierta:
            barras_en_pos += 1
            cae_bajo_nivel = close_arr[i] < nivel_soporte
            cierre_forzoso = hour_arr[i] >= hora_cierre_dia
            cumple_hold = barras_en_pos >= hold_bars
            if cae_bajo_nivel or cierre_forzoso or cumple_hold:
                salidas_arr[i] = True
                posicion_abierta = False
                barras_en_pos = 0
                nivel_soporte = np.nan

        if not posicion_abierta and entradas_arr[i]:
            posicion_abierta = True
            barras_en_pos = 0
            nivel_soporte = rango_max_arr[i]

    salidas = pd.Series(salidas_arr, index=idx)

    return entradas, salidas