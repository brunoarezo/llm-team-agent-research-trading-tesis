import pandas as pd
import numpy as np

# Hora fija (no calibrable) de cierre forzoso del día de negociación combinado.
# Es un límite estructural de calendario (fin de la sesión solapada), no un
# valor que se optimice ni que dependa de información futura de los datos.
_CIERRE_HORA = 23

PARAM_SPACE = {
    "hora_eval": (6, 16, "int"),
    "vent_barras": (1, 6, "int"),
    "vol_n": (10, 100, "int"),
    "umbral": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, hora_eval, vent_barras, vol_n, umbral, hold_bars):
    a, b, idx = _alinear(df_a, df_b)

    # Retorno log relativo gdaxi vs sp500 (nivel, sin anclar todavia).
    la = np.log(a["close"])
    lb = np.log(b["close"])
    spread_ret = la - lb

    # Clave de dia (fecha calendario) para agrupar barras de una misma sesion.
    day = pd.Series(idx.normalize(), index=idx)

    # Ancla = primera barra cerrada del dia (referencia previa a la sesion
    # europea, que arrastra el cierre americano anterior). transform('first')
    # solo usa la barra mas temprana de cada grupo -> nunca informacion futura.
    anchor_spread = spread_ret.groupby(day).transform("first")

    # Exceso de retorno del DAX sobre el SP500 acumulado desde el ancla del dia.
    d = spread_ret - anchor_spread

    # Retorno horario del spread log (solo usa barra actual y la anterior).
    diff_spread = spread_ret.diff()

    # Volatilidad horaria reciente del spread (ventana trailing, causal).
    sigma_hourly = diff_spread.rolling(int(vol_n), min_periods=int(vol_n)).std()

    # Barras transcurridas desde el ancla del dia (0 en la propia barra ancla).
    bars_elapsed = spread_ret.groupby(day).cumcount()
    bars_elapsed_eff = bars_elapsed.clip(lower=1)

    # Normalizacion: desplazamiento acumulado / vol proyectada al horizonte.
    s = d / (sigma_hourly * np.sqrt(bars_elapsed_eff))

    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(
        {
            "spread_ret": spread_ret,
            "anchor_spread": anchor_spread,
            "d": d,
            "diff_spread": diff_spread,
            "sigma_hourly": sigma_hourly,
            "bars_elapsed": bars_elapsed,
            "s": s,
            "hour": hour,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, hora_eval, vent_barras, vol_n, umbral, hold_bars):
    idx_full = df_a.index

    ind = indicators(df_a, df_b, hora_eval, vent_barras, vol_n, umbral, hold_bars)
    idx = ind.index

    s = ind["s"]
    hour = ind["hour"]

    # Ventana de evaluacion: tramo previo a la apertura de Nueva York, cuando
    # el flujo domestico europeo ya se ha ejecutado.
    eval_window = (hour >= hora_eval) & (hour < (hora_eval + vent_barras))

    # Barra de cierre forzoso del dia (condicion causal: solo depende de la
    # propia barra, nunca de barras futuras).
    forced_close = hour >= _CIERRE_HORA

    # Spread barato -> largo el spread (comprar gdaxi, vender sp500).
    entradas_largo = eval_window & (s < -umbral) & (~forced_close)
    # Spread caro -> corto el spread (vender gdaxi, comprar sp500).
    entradas_corto = eval_window & (s > umbral) & (~forced_close)

    # Mutuamente excluyentes por construccion (umbral > 0), se refuerza
    # explicitamente por seguridad.
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & (~solapadas)
    entradas_corto = entradas_corto & (~solapadas)

    # Salida por tiempo: hold_bars barras despues de la entrada. shift(+n) solo
    # usa el valor de una barra pasada (n barras atras) para la barra actual,
    # por lo que es estrictamente causal (no es shift(-n)).
    salida_por_tiempo_largo = entradas_largo.shift(int(hold_bars), fill_value=False)
    salida_por_tiempo_corto = entradas_corto.shift(int(hold_bars), fill_value=False)

    # Cierre forzoso de fin de dia se suma como salida adicional (si no hay
    # posicion abierta, la señal simplemente no tiene efecto).
    salidas_largo = salida_por_tiempo_largo | forced_close
    salidas_corto = salida_por_tiempo_corto | forced_close

    # Realineado con el marco de referencia: barras sin dato comun -> sin señal.
    entradas_largo = entradas_largo.reindex(idx_full, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx_full, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx_full, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx_full, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto