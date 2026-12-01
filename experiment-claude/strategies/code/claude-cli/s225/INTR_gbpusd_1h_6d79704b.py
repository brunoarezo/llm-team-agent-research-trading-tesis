import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 16, "int"),      # hora UTC de entrada, dentro del solapamiento Londres-NY
    "n_dias": (1, 5, "int"),               # nº de días de la semana (desde lunes) incluidos en el patrón
    "umbral_ret": (0.2, 3.0, "float"),     # umbral en desviaciones típicas del retorno de sesión europea
    "lookback": (10, 60, "int"),           # días usados para medir el rango típico (volatilidad) de la ventana
    "hold_bars": (1, 6, "int"),            # barras (horas) que se mantiene la posición tras la entrada
}


def indicators(df, hora_entrada, n_dias, umbral_ret, lookback, hold_bars):
    hora_entrada = int(hora_entrada)
    lookback = int(lookback)

    # Cierre de la última barra cerrada antes de la entrada (barra hora_entrada - 1),
    # que en datos horarios continuos es exactamente la barra anterior -> shift(1).
    lag_close_prev = df["close"].shift(1)

    # Apertura de la sesión europea (07:00 UTC). Nº de barras hacia atrás desde
    # hora_entrada hasta las 07:00 UTC = hora_entrada - 7 (siempre >= 6 dado el rango 13-16).
    barras_desde_apertura = hora_entrada - 7
    lag_open_europa = df["open"].shift(barras_desde_apertura)

    # Retorno acumulado de la sesión europea previa ya cerrada (solo mira al pasado).
    ret_sesion = lag_close_prev / lag_open_europa - 1.0

    # Rango típico (desviación estándar) de esa métrica sobre 'lookback' días,
    # aproximando 24 barras horarias por día de calendario.
    ventana_barras = max(lookback * 24, 24)
    min_periodos = max(lookback * 4, 24)
    vol_ret_sesion = ret_sesion.rolling(window=ventana_barras, min_periods=min_periodos).std()

    z_score = ret_sesion / vol_ret_sesion.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_sesion": ret_sesion,
            "vol_ret_sesion": vol_ret_sesion,
            "z_score": z_score,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, n_dias, umbral_ret, lookback, hold_bars):
    hora_entrada = int(hora_entrada)
    n_dias = int(n_dias)
    hold_bars = int(hold_bars)

    ind = indicators(df, hora_entrada, n_dias, umbral_ret, lookback, hold_bars)

    hour = df.index.hour
    dow = df.index.dayofweek

    dias_incluidos = set(range(min(max(n_dias, 1), 5)))  # {0,...,n_dias-1}, 0=lunes

    cond_hora = hour == hora_entrada
    cond_dia = pd.Series(dow, index=df.index).isin(dias_incluidos).to_numpy()
    cond_ret_negativo = ind["z_score"] < -float(umbral_ret)

    entries = pd.Series(cond_hora & cond_dia, index=df.index) & cond_ret_negativo.fillna(False)
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de la entrada (mira solo al pasado).
    exits_por_hold = entries.shift(hold_bars, fill_value=False)

    # Cierre forzoso a las 20:00 UTC si la posición sigue abierta.
    exits_forzoso = pd.Series(hour == 20, index=df.index)

    exits = (exits_por_hold | exits_forzoso).fillna(False).astype(bool)

    return entries, exits