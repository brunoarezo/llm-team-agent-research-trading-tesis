import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),        # 0=lunes ... 4=viernes, día de la semana objetivo (centro: miércoles=2)
    "hora_entrada": (0, 20, "int"),      # fase horaria objetivo dentro del día (se ajusta a la hora real más cercana presente en los datos)
    "sma_largo": (20, 100, "int"),       # periodo de la media móvil de tendencia de fondo
    "hold_bars": (2, 15, "int"),         # barras de permanencia máxima tras la entrada
    "umbral_ret": (-0.05, -0.005, "float"),  # retorno mínimo (negativo) desde el cierre de la semana previa exigido para entrar
}


def _nearest_hour(df, hora_entrada):
    """Ajusta hora_entrada a la hora de cierre de barra realmente presente en el índice."""
    horas_disponibles = np.array(sorted(pd.unique(df.index.hour)))
    if len(horas_disponibles) == 0:
        return 0
    idx = int(np.argmin(np.abs(horas_disponibles - hora_entrada)))
    return int(horas_disponibles[idx])


def _retorno_desde_semana_previa(df):
    """Retorno del close actual respecto al cierre de la última barra de la semana anterior
    (semana definida de sábado a viernes). Solo usa información ya cerrada y pasada."""
    cierre_semanal = df["close"].resample("W-FRI").last()
    cierre_semanal.index = cierre_semanal.index.to_period("W-FRI")
    cierre_semana_previa = cierre_semanal.shift(1)

    periodo_barra = df.index.to_period("W-FRI")
    prev_close = pd.Series(periodo_barra, index=df.index).map(cierre_semana_previa)

    return df["close"] / prev_close - 1.0


def indicators(df, dia_entrada, hora_entrada, sma_largo, hold_bars, umbral_ret):
    sma_largo_period = max(int(round(sma_largo)), 2)

    sma = df["close"].rolling(sma_largo_period).mean()
    ret_semana = _retorno_desde_semana_previa(df)
    stop_level = df["low"].rolling(3).min().shift(1)

    hora_objetivo = _nearest_hour(df, hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma
    out["ret_since_prev_week"] = ret_semana
    out["stop_level"] = stop_level
    out["weekday"] = df.index.weekday
    out["hour"] = df.index.hour
    out["hora_objetivo"] = hora_objetivo
    return out


def generate_signals(df, dia_entrada, hora_entrada, sma_largo, hold_bars, umbral_ret):
    ind = indicators(df, dia_entrada, hora_entrada, sma_largo, hold_bars, umbral_ret)

    dia_objetivo = int(round(dia_entrada))
    dia_objetivo = min(max(dia_objetivo, 0), 4)
    hora_objetivo = int(ind["hora_objetivo"].iloc[0]) if len(ind) else 0
    hold = max(int(round(hold_bars)), 1)

    cond_dia_hora = (ind["weekday"] == dia_objetivo) & (ind["hour"] == hora_objetivo)
    cond_semana_debil = ind["ret_since_prev_week"] < umbral_ret
    cond_tendencia = df["close"] > ind["sma_largo"]
    cond_validas = ind["ret_since_prev_week"].notna() & ind["sma_largo"].notna() & ind["stop_level"].notna()

    entradas_candidatas = (cond_dia_hora & cond_semana_debil & cond_tendencia & cond_validas).to_numpy()

    n = len(df)
    close_vals = df["close"].to_numpy()
    stop_vals = ind["stop_level"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    posiciones_entrada = np.flatnonzero(entradas_candidatas)

    for i in posiciones_entrada:
        if i + 1 >= n:
            continue  # sin barras futuras para gestionar/cerrar la operación

        nivel_stop = stop_vals[i]
        fin_ventana = min(i + hold, n - 1)

        salida = fin_ventana
        for j in range(i + 1, fin_ventana + 1):
            if close_vals[j] < nivel_stop:
                salida = j
                break

        entries[i] = True
        exits[salida] = True

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)