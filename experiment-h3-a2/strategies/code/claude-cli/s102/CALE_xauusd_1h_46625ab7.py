import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "hora_apertura_asia": (0, 4, "int"),
    "hora_fin_asia": (5, 9, "int"),
    "hold_bars": (2, 6, "int"),
    "dia_activo_max": (2, 4, "int"),
}


def _dias_activos(dia_activo_max):
    # dia_activo_max controla el límite superior del rango de días operados
    # (0=lunes ... 4=viernes). Con el valor por defecto (3) equivale a
    # {miércoles, jueves}. Ampliarlo a 4 añade el viernes; reducirlo a 2
    # deja solo el miércoles.
    dias = [2, 3]
    dias = [d for d in dias if d <= dia_activo_max]
    if not dias:
        dias = [dia_activo_max]
    return sorted(set(dias))


def indicators(df, hora_entrada, hora_apertura_asia, hora_fin_asia, hold_bars, dia_activo_max):
    idx = df.index
    horas = idx.hour
    dow = idx.dayofweek

    ret_barra = df["close"].pct_change()

    # Máscara de sesión asiática cerrada: barras cuya hora cae en
    # [hora_apertura_asia, hora_fin_asia), es decir, ya cerradas antes
    # de la barra de entrada (que ocurre en hora_entrada, posterior).
    en_asia = (horas >= hora_apertura_asia) & (horas < hora_fin_asia)
    ret_asia_bruto = ret_barra.where(en_asia, 0.0)

    # Retorno acumulado de la sesión asiática por día calendario, usando
    # solo información ya cerrada (cumsum dentro del día, sin mirar adelante).
    dia = pd.Series(idx.date, index=idx)
    ret_acum_dia = ret_asia_bruto.groupby(dia).cumsum()

    # Al llegar a la barra de entrada, tomamos el último valor acumulado
    # de la sesión asiática ya cerrada de ese mismo día (ffill dentro del
    # día, sin usar datos futuros: solo arrastra el último valor conocido).
    sesgo_asia = ret_acum_dia.where(en_asia).groupby(dia).ffill()

    dias_activos = _dias_activos(dia_activo_max)
    es_dia_activo = pd.Series(np.isin(dow, dias_activos), index=idx)
    es_hora_entrada = pd.Series(horas == hora_entrada, index=idx)

    out = pd.DataFrame(index=idx)
    out["ret_barra"] = ret_barra
    out["en_asia"] = en_asia.astype(int)
    out["sesgo_asia_acumulado"] = sesgo_asia
    out["es_dia_activo"] = es_dia_activo.astype(int)
    out["es_hora_entrada"] = es_hora_entrada.astype(int)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, hora_entrada, hora_apertura_asia, hora_fin_asia, hold_bars, dia_activo_max):
    ind = indicators(df, hora_entrada, hora_apertura_asia, hora_fin_asia, hold_bars, dia_activo_max)

    condicion_hora_dia = (ind["es_hora_entrada"] == 1) & (ind["es_dia_activo"] == 1)
    sesgo_no_alcista = ind["sesgo_asia_acumulado"] <= 0

    entries = (condicion_hora_dia & sesgo_no_alcista).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo fijo: hold_bars barras (cerradas) después de la entrada.
    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    hb = int(hold_bars)
    for pos in entry_positions:
        salida_pos = pos + hb
        if salida_pos < n:
            exit_arr[salida_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits