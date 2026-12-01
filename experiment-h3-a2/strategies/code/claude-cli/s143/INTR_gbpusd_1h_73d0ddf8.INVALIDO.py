import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),      # ventana del ATR diario (dias)
    "umbral_ret": (0.3, 3.0, "float"),  # multiplo de ATR que define "liquidacion" del viernes
    "hora_entrada": (14, 22, "int"),    # hora UTC minima del viernes para evaluar la entrada
    "hora_salida": (0, 10, "int"),      # hora UTC minima del lunes (o primer dia habil) para salir
    "stop_ganancia": (0.3, 3.0, "float"),  # multiplo de ATR de recuperacion que dispara salida anticipada
}


def _contexto(df, atr_periodo, umbral_ret, hora_entrada, hora_salida, stop_ganancia):
    """Calcula, de forma causal (solo con barras ya cerradas), todas las
    series continuas que necesitan tanto indicators() como generate_signals()."""

    idx = df.index
    date_key = idx.normalize()

    # --- ATR(14) diario, calculado con dias completos ya cerrados ---
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])  # elimina fines de semana / dias sin barras

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    # shift(1): en cualquier barra intradia del dia D solo se conoce el ATR
    # calculado con dias cerrados hasta D-1 (el TR de D aun no esta completo).
    atr_daily_prev = atr_daily.shift(1)

    # Mapear el ATR diario (ya desfasado) a cada barra horaria, de forma causal.
    atr_prev_hourly = atr_daily_prev.reindex(date_key, method="ffill")
    atr_prev_hourly.index = idx

    # --- Retorno acumulado del viernes desde su apertura ---
    date_key_series = pd.Series(date_key, index=idx)
    open_of_day = df.groupby(date_key_series)["open"].transform("first")
    ret_acum_viernes = df["close"] - open_of_day

    umbral_precio = umbral_ret * atr_prev_hourly

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_viernes = dow == 4
    cumple_hora_entrada = hour >= hora_entrada

    entradas_raw = (
        es_viernes
        & cumple_hora_entrada
        & atr_prev_hourly.notna()
        & (ret_acum_viernes < -umbral_precio)
    )

    # --- Referencias de la entrada mas reciente (propagadas solo hacia adelante) ---
    tiempos = pd.Series(idx, index=idx)
    last_entry_time = tiempos.where(entradas_raw).ffill()
    last_entry_price = df["close"].where(entradas_raw).ffill()
    last_entry_atr = atr_prev_hourly.where(entradas_raw).ffill()

    horas_desde_entrada = (tiempos - last_entry_time).dt.total_seconds() / 3600.0
    ventana_activa = (horas_desde_entrada >= 0) & (horas_desde_entrada <= 120)

    stop_precio_objetivo = last_entry_price + stop_ganancia * last_entry_atr

    return {
        "dow": dow,
        "hour": hour,
        "atr_diario_prev": atr_prev_hourly,
        "ret_acum_viernes": ret_acum_viernes,
        "umbral_precio": umbral_precio,
        "entradas_raw": entradas_raw,
        "last_entry_price": last_entry_price,
        "last_entry_atr": last_entry_atr,
        "horas_desde_entrada": horas_desde_entrada,
        "ventana_activa": ventana_activa,
        "stop_precio_objetivo": stop_precio_objetivo,
    }


def indicators(df, atr_periodo, umbral_ret, hora_entrada, hora_salida, stop_ganancia):
    ctx = _contexto(df, atr_periodo, umbral_ret, hora_entrada, hora_salida, stop_ganancia)
    return pd.DataFrame(
        {
            "atr_diario_prev": ctx["atr_diario_prev"],
            "ret_acum_viernes": ctx["ret_acum_viernes"],
            "umbral_precio": ctx["umbral_precio"],
            "last_entry_price": ctx["last_entry_price"],
            "last_entry_atr": ctx["last_entry_atr"],
            "horas_desde_entrada": ctx["horas_desde_entrada"],
            "stop_precio_objetivo": ctx["stop_precio_objetivo"],
        },
        index=df.index,
    )


def generate_signals(df, atr_periodo, umbral_ret, hora_entrada, hora_salida, stop_ganancia):
    ctx = _contexto(df, atr_periodo, umbral_ret, hora_entrada, hora_salida, stop_ganancia)

    entries = ctx["entradas_raw"].fillna(False)

    dow = ctx["dow"]
    hour = ctx["hour"]
    ventana_activa = ctx["ventana_activa"]

    # Salida programada: primer dia habil (lunes a jueves, cubre festivos)
    # con hora >= hora_salida, dentro de la ventana posterior a la entrada.
    dia_habil_post_finde = dow.isin([0, 1, 2, 3])
    cumple_hora_salida = hour >= hora_salida
    exit_scheduled = ventana_activa & dia_habil_post_finde & cumple_hora_salida

    # Salida anticipada: el precio recupera stop_ganancia * ATR desde la entrada.
    recuperacion = df["close"] - ctx["last_entry_price"]
    exit_profit = (
        ventana_activa
        & (dow != 4)
        & ctx["last_entry_atr"].notna()
        & (recuperacion >= stop_ganancia * ctx["last_entry_atr"])
    )

    exits = (exit_scheduled | exit_profit).fillna(False)

    return entries, exits