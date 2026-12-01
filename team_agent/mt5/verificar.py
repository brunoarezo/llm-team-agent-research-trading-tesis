"""El ciclo completo de verificación de un port, de punta a punta.

Fuente: decisions/0059 (las dos etapas) y el skill `mt5-testing`.

POR QUÉ EXISTE
    Verificar quince estrategias a mano es repetir quince veces la misma
    secuencia de ocho pasos, y cada repetición es una ocasión de saltarse uno.
    Aquí la secuencia está escrita una vez.

    Lo que NO automatiza es la traducción de la lógica: cada `.mq5` se escribe
    a mano contra su fuente de Python. Esto conduce el ciclo, no lo piensa.

EL SÍMBOLO DEL BRÓKER NO SE ADIVINA
    `sp500` en el repo es `US500` en IC Markets y sería otro en otro bróker. La
    tabla es explícita porque un símbolo mal emparejado produce una etapa 2 que
    corre, da números y describe otro activo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from team_agent.mt5 import conciliar as C
from team_agent.mt5 import conciliar_par as CP
from team_agent.mt5 import metricas, metricas_par, siembra, terminal

# Nuestro nombre -> el del bróker. Verificado contra `symbols_get()` del
# terminal conectado a Raw Trading (IC Markets).
SIMBOLOS_BROKER = {
    "sp500": "US500",
    "ndx": "USTEC",
    "xauusd": "XAUUSD",
    "usdjpy": "USDJPY",
    "xtiusd": "XTIUSD",
    "usdchf": "USDCHF",
    # El DAX se llama DE40 en este bróker: ni GER40 ni GDAXI existen.
    "gdaxi": "DE40",
    # Verificado: el terminal tiene historia descargada de JP225. Cierra el
    # pendiente que decisions/0100 dejó anotado (decisions/0102).
    "ni225": "JP225",
    # Añadidos al portar la plata, el euro-yen y el cable. La etapa 2 de
    # BREA_xagusd_2h_0abd5775 murió con KeyError: 'xagusd' pese a haber pasado
    # la etapa 1 al 100%, así que el mapa incompleto no avisa hasta que ya se
    # gastó la corrida (decisions/0102).
    "xagusd": "XAGUSD",
    "eurjpy": "EURJPY",
    "gbpusd": "GBPUSD",
    # Instrumentos de las 6 estrategias de par. Verificados contra la historia
    # realmente descargada del terminal, como exige decisions/0102.
    "audjpy": "AUDJPY",
    "eurusd": "EURUSD",
    "gbpjpy": "GBPJPY",
    # El Brent llegó con CALE_xbrusd_4h_98e18939, aprobada mientras se portaban
    # los pares. Verificado: 10.831 barras de 4h descargadas entre 2018 y 2025,
    # menos que un cruce de divisas porque el crudo cotiza menos horas.
    "xbrusd": "XBRUSD",
    # Llegó con una aprobada nueva mientras se cerraba la etapa 2. Verificado:
    # 43.550 barras de 1h descargadas entre 2018 y 2025. Cotiza en LIBRAS, así
    # que necesita la conversión de decisions/0112 para medirse en dólares.
    "eurgbp": "EURGBP",
    # Llegaron con las aprobadas de las sesiones 112-180 (2026-09-12). Verificado
    # con copy_rates_range: 13.086 barras de 4h de cada uno entre 2018-01-02 y
    # 2026-06-01, las mismas que USDCHF y EURUSD.
    "audusd": "AUDUSD",
    "usdcad": "USDCAD",
    # Llegó con MEAN_nzdusd_1h_116225cd y el par NZDUSD-USDCAD (sesiones 252 y
    # 268). Verificado con copy_rates_range: 52.313 barras de 1h y 13.086 de 4h
    # entre 2018-01-02 y 2026-06-01, las mismas que USDCAD.
    "nzdusd": "NZDUSD",
    # Llegaron con la ampliacion del universo a acciones y cripto
    # (decisions/0131). Verificado con copy_rates_range 2018-01-02 a
    # 2026-10-02: AAPL/MSFT/AMZN/NVDA/TSLA tienen 15.325 barras de 1h desde
    # 2018 en el simbolo ".NAS" (NO ".NAS-24", que es solo post-mercado y
    # arranca en 2025-11-12 con 5.000 barras). BTCUSD y ETHUSD cotizan sin
    # sufijo, con 68.824 y 55.393 barras de 1h desde 2018.
    "aapl": "AAPL.NAS",
    "msft": "MSFT.NAS",
    "amzn": "AMZN.NAS",
    "nvda": "NVDA.NAS",
    "tsla": "TSLA.NAS",
    "qqq": "QQQ.NAS",  # el CFD del ETF del Nasdaq 100; historia desde 2018 (4/10/2026)
    "btcusd": "BTCUSD",
    "ethusd": "ETHUSD",
}

# La puerta de decisions/0059: emparejadas por barra de señal, y de esas, las
# que además coinciden en la barra de salida.
PUERTA_EMPAREJADAS = 0.99
PUERTA_SALIDA = 0.99

DEPOSITO = 100_000.0


@dataclass
class Resultado:
    strategy_id: str
    nombre: str
    symbol: str
    timeframe: str
    n_python: int
    n_etapa1: int
    n_etapa2: int
    pct_emparejadas: float
    pct_salida: float
    diagnostico: object
    metricas: dict[str, list[float]]  # nombre -> [python, etapa1, etapa2]
    curva: list[list] = field(default_factory=list)
    error: str | None = None

    @property
    def pasa_la_puerta(self) -> bool:
        return (self.pct_emparejadas >= PUERTA_EMPAREJADAS
                and self.pct_salida >= PUERTA_SALIDA)


def nombre_custom(symbol: str, timeframe: str) -> str:
    """El símbolo personalizado que lleva NUESTROS datos, uno por timeframe.

    El timeframe va en el NOMBRE a propósito. El tester guarda una caché de
    la historia de cada símbolo en `Tester/.../bases/` y no la rehace cuando
    el símbolo personalizado cambia por debajo: si `SP500_TESIS` se sembró
    primero a 4h, las corridas siguientes a 2h o a 1h siguen recibiendo las
    barras de 4h aunque el ini pida `Period=H2`, y el experto opera sobre un
    timeframe que no es el suyo. No da error: da un port que empareja el 5%
    y parece un fallo de lógica (decisions/0074).
    """
    return f"{symbol.upper()}_TESIS_{timeframe.upper()}"


def sembrar(t: terminal.Terminal, symbol: str, timeframe: str,
            barras: pd.DataFrame) -> str:
    """Crea el símbolo personalizado con nuestras barras. Idempotente.

    Los decimales salen de `siembra.especificacion`, que los deduce de los
    precios. Fijarlos a mano es un error silencioso: con 2 decimales, un
    USD/JPY de 107,214 se siembra como 107,21 y todas las condiciones que
    quedan al filo de un umbral cambian de lado. Da un port que empareja el
    95% y parece un fallo de logica (decisions/0074).
    """
    custom = nombre_custom(symbol, timeframe)
    digitos = int(siembra.especificacion(symbol, barras)["digits"])
    csv = t.datos / "MQL5" / "Files" / f"tesis_{symbol}_{timeframe}.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    siembra.escribir_csv(siembra.expandir_a_m1(barras, timeframe), csv)

    params = {"InpArchivo": csv.name, "InpSimbolo": custom, "InpDigitos": digitos,
              "InpContrato": 100.0, "InpRehacer": True}
    terminal.escribir_set(t, "SembrarSimbolo", params)
    ini = t.datos / "tesis_sembrar.ini"
    ini.write_text(
        terminal.ini_script(script="SembrarSimbolo", simbolo="EURUSD",
                            timeframe="4h", parametros=params),
        encoding="utf-8")
    terminal.correr_script(t, ini)
    return custom


def factor_divisa(t: terminal.Terminal, simbolo: str) -> float:
    """Cuánto vale, en divisa de cuenta, una unidad de la divisa de cotización.

    POR QUÉ HACE FALTA
        `metricas.pnl` calcula `tamaño * (precio_salida - precio_entrada)`. Eso
        está en la divisa de COTIZACIÓN: en AUDJPY son yenes, y sumarlos a un
        capital en dólares no significa nada.

        No se notaba porque el arnés tenía el error simétrico —dividía dólares
        por yenes al calcular el lote— y los dos se cancelaban a medias. Al
        corregir el lote (decisions/0112), el desajuste que quedaba saltó a la
        vista: el retorno de la etapa 2 pasó a salir 51, 64 y 103.

    CÓMO SE OBTIENE
        `tick_value / tick_size` es el valor en divisa de cuenta de una unidad
        de precio POR LOTE, así que dividido por el tamaño de contrato da el
        valor de una unidad de cotización. En los símbolos cotizados en la
        divisa de la cuenta vale exactamente 1, así que la etapa 1 —que corre
        sobre símbolos sembrados en USD— no se mueve.

    ES UNA APROXIMACIÓN, Y CONVIENE SABERLO
        El terminal da el factor de HOY, y el tipo de cambio se movió durante el
        periodo: el USD/JPY fue de 110 a 154 entre 2018 y 2026. Las razones
        —Sharpe, drawdown relativo— aguantan mucho mejor ese sesgo que el
        retorno absoluto, que queda medido a tipo de cambio constante. Se
        prefiere a la alternativa, que era medirlo en yenes tratados como
        dólares.
    """
    import MetaTrader5 as mt5

    mt5.initialize(path=str(t.exe))
    try:
        mt5.symbol_select(simbolo, True)
        info = mt5.symbol_info(simbolo)
        if info is None or not info.trade_tick_size or not info.trade_contract_size:
            return 1.0
        return (info.trade_tick_value / info.trade_tick_size) / info.trade_contract_size
    finally:
        mt5.shutdown()


def factor_divisa_serie(t: terminal.Terminal, simbolo: str, timeframe: str,
                        indice: pd.DatetimeIndex) -> pd.Series:
    """El factor de `factor_divisa`, pero barra a barra.

    POR QUÉ NO BASTA EL CONSTANTE
        El terminal solo da el tipo de cambio de hoy, y el periodo son ocho
        años: el USD/JPY fue de 110 en 2018 a 154 en 2026. Medido sobre
        `TREN_usdjpy_2h_e6e4f22b`, el factor constante deja el nocional de la
        primera operación en 0,731 del capital en vez de 1,0 — y
        0,731 × (154/110) = 1,02, que es exactamente la deriva del cambio.

    CÓMO SE OBTIENE
        Si la divisa de beneficio es C, hace falta el cambio C→USD en cada
        fecha. Se busca el par directo `CUSD` y, si no existe, el inverso
        `USDC` y se invierte. Para JPY sale de USDJPY, para EUR de EURUSD.

        Si no hay ninguno de los dos, se cae al factor constante y se avisa por
        el valor devuelto —una serie plana—, que es exactamente lo que había
        antes: peor, pero nunca peor que antes.

    LO EXACTO SERÍA OTRA COSA
        MT5 conoce el beneficio de cada operación en divisa de cuenta, con la
        conversión al cambio del momento, y el arnés podría escribirlo en el
        CSV. No se hace aquí porque obligaría a que `metricas.py` dejara de
        calcular el P&L desde los precios, y ese código lo comparten las dos
        etapas y las 74 verificaciones. Queda anotado como la vía exacta.
    """
    import MetaTrader5 as mt5

    mt5.initialize(path=str(t.exe))
    try:
        mt5.symbol_select(simbolo, True)
        info = mt5.symbol_info(simbolo)
        if info is None:
            return pd.Series(1.0, index=indice)
        divisa = info.currency_profit
        cuenta = mt5.account_info()
        cuenta = cuenta.currency if cuenta else "USD"
        if divisa == cuenta:
            return pd.Series(1.0, index=indice)
        directo, inverso = f"{divisa}{cuenta}", f"{cuenta}{divisa}"
        nombres = {s.name for s in mt5.symbols_get()}
        par = directo if directo in nombres else (inverso if inverso in nombres else None)
    finally:
        mt5.shutdown()

    if par is None:
        return pd.Series(factor_divisa(t, simbolo), index=indice)

    barras = barras_del_broker(t, par, timeframe, indice[0], indice[-1])
    if barras.empty:
        return pd.Series(factor_divisa(t, simbolo), index=indice)

    tasa = barras["close"].reindex(indice).ffill().bfill()
    return tasa if par == directo else 1.0 / tasa


def _factor_en(factor, fila) -> float:
    """El factor en la barra de salida de la operación, o el escalar si lo es."""
    if not isinstance(factor, pd.Series):
        return float(factor)
    barra = fila.barra_ejecucion_salida
    if pd.isna(barra):
        barra = fila.barra_ejecucion_entrada
    idx = factor.index.searchsorted(pd.Timestamp(barra), side="right") - 1
    return float(factor.iloc[max(idx, 0)])


def _operaciones_mt5(csv: Path, indice: pd.DatetimeIndex,
                     deposito: float = DEPOSITO,
                     factor: float | pd.Series = 1.0) -> list:
    """Lee el CSV del arnés. Vacío si el experto no llegó a escribir."""
    if not csv.exists():
        return []
    tabla = pd.read_csv(csv)
    salida = []
    for r in tabla.itertuples():
        salida.append(C.Operacion.desde_ejecucion(
            n=int(r.n), direccion=r.direccion,
            barra_ejecucion_entrada=pd.Timestamp(r.barra_ejecucion_entrada),
            precio_entrada=float(r.precio_entrada),
            barra_ejecucion_salida=(pd.Timestamp(r.barra_ejecucion_salida)
                                    if pd.notna(r.barra_ejecucion_salida) else None),
            precio_salida=(float(r.precio_salida)
                           if pd.notna(r.precio_salida) else None),
            # El tamaño se escala por el factor de divisa para que el P&L
            # salga en divisa de cuenta. Con símbolos en USD el factor es 1.
            # Se toma el de la barra de SALIDA: es donde se materializa el
            # resultado, y congelarlo ahí es preferible a promediar.
            tamano=float(r.tamano) * _factor_en(factor, r), indice=indice))
    return metricas.normalizar_al_capital_base(salida, deposito)


def _aperturas_mt5(csv: Path, indice: pd.DatetimeIndex,
                   simbolo_a: str, simbolo_b: str,
                   deposito: float = DEPOSITO,
                   factor_a: float | pd.Series = 1.0,
                   factor_b: float | pd.Series = 1.0) -> list:
    """Lee el CSV del arnés de par. Vacío si el experto no llegó a escribir.

    El archivo lleva UNA FILA POR PATA unidas por la columna `apertura`, que es
    la misma agrupación que `records_readable` hace por `Entry Timestamp`
    (decisions/0098). Agrupar por ella a los dos lados hace la comparación
    simétrica por construcción.

    Una apertura con una sola fila no se descarta en silencio: sería
    indistinguible de una que nunca se intentó, que es el error de
    decisions/0104. Se deja pasar el `ValueError` de `desde_ejecucion`.
    """
    if not csv.exists():
        return []
    tabla = pd.read_csv(csv)
    if tabla.empty:
        return []
    # Cada pata lleva SU factor: un par puede tener las dos patas en divisas
    # de cotización distintas, y aplicar uno solo desequilibraría el spread.
    tabla = tabla.copy()
    por_simbolo = {simbolo_a: factor_a, simbolo_b: factor_b}
    tabla["tamano"] = [
        f.tamano * _factor_en(por_simbolo.get(f.simbolo, 1.0), f)
        for f in tabla.itertuples()
    ]
    salida = [CP.Apertura.desde_ejecucion(filas, indice, simbolo_a, simbolo_b)
              for _, filas in tabla.groupby("apertura", sort=True)]
    return metricas_par.normalizar_al_capital_base_par(salida, deposito)


def correr_etapa(t: terminal.Terminal, *, experto: str, simbolo: str,
                 timeframe: str, params: dict, salida_csv: str,
                 desde: pd.Timestamp, hasta: pd.Timestamp, etiqueta: str,
                 deposito: float = DEPOSITO,
                 desde_operativo: pd.Timestamp | None = None,
                 hasta_operativo: pd.Timestamp | None = None) -> Path:
    """Lanza una etapa del tester y devuelve la ruta del CSV de operaciones.

    `desde`/`hasta` son la ventana de DATOS (`FromDate`/`ToDate`): qué recorre el tester, y por tanto desde dónde
    calientan los indicadores del port. `desde_operativo`/`hasta_operativo` son la ventana OPERATIVA
    (`InpDesde`/`InpHasta`): cuándo el arnés puede abrir, por la guarda `EnVentana()`. Normalmente coinciden; el
    lote del bróker separa el arranque para correr solo el tramo nuevo sin cambiar el calentamiento, y la
    validación separa también el final para cortar en una hora exacta, que `ToDate` no sabe expresar
    (decisions/0139)."""
    destino = t.comun / salida_csv
    destino.unlink(missing_ok=True)  # no leer el de la corrida anterior

    ini = Path(f"experiment/mt5_{etiqueta}.ini").resolve()
    ini.parent.mkdir(parents=True, exist_ok=True)
    ini.write_text(terminal.ini_tester(
        experto=experto, simbolo=simbolo, timeframe=timeframe,
        desde=desde, hasta=hasta, informe=etiqueta,
        parametros={**params, "InpSalida": salida_csv,
                    "InpDesde": desde if desde_operativo is None else desde_operativo,
                    "InpHasta": hasta if hasta_operativo is None else hasta_operativo},
        deposito=deposito), encoding="utf-8")
    terminal.correr_tester(t, ini)

    # El arnés SIEMPRE escribe el CSV, aunque sea solo la cabecera: `Fin()` se
    # llama desde `OnDeinit` pase lo que pase. Así que si el archivo no está,
    # la corrida no ocurrió — y eso no es lo mismo que una estrategia que no
    # opera, aunque `_operaciones_mt5` devuelva lo mismo en los dos casos.
    #
    # Se ha visto pasar: dos corridas de un mismo lote no se ejecutaron y se
    # reportaron como "0 operaciones", una de ellas a punto de declararse como
    # el hallazgo de una estrategia inejecutable (decisions/0104).
    if not destino.exists():
        raise RuntimeError(
            f"el tester no llegó a correr {experto} sobre {simbolo}: "
            f"el arnés no escribió {destino.name}. Reintentar; si se repite, "
            "mirar el log del agente en MetaQuotes/Tester/*/logs."
        )
    return destino


def inicio_efectivo(t: terminal.Terminal, defecto: pd.Timestamp) -> pd.Timestamp:
    """Desde qué barra pudo operar de verdad el tester.

    MT5 adelanta el arranque para tener historia con la que formar
    indicadores, y lo anuncia en su log:

        XAUUSD_TESIS: start time changed to 2018.06.05 00:00 to provide data
        at beginning

    Sin leerlo, la conciliación compara operaciones que el experto **nunca tuvo
    ocasión de hacer**: en USD/JPY a 2h el tester se comió las primeras 143
    barras y el port aparecía con un 95% de emparejamiento que parecía un
    defecto de lógica (decisions/0074).

    Devuelve `defecto` si el log no dice nada, que es el caso cuando no hizo
    falta adelantar nada.
    """
    import re

    logs = sorted((t.datos / "Tester" / "logs").glob("*.log"),
                  key=lambda f: f.stat().st_mtime, reverse=True)
    for archivo in logs[:2]:
        try:
            texto = archivo.read_text(encoding="utf-16", errors="replace")
        except OSError:
            continue
        hallados = re.findall(
            r"start time changed to (\d{4}\.\d{2}\.\d{2} \d{2}:\d{2})", texto)
        if hallados:
            return pd.Timestamp(hallados[-1].replace(".", "-"))
    return defecto


# Holgura contra el redondeo del lote: se busca que la pata mas chica pida al
# menos cien veces el lote minimo, o sea un error de redondeo por debajo del 1%.
LOTES_MINIMOS_DESEADOS = 100


def valor_por_lote(t: terminal.Terminal, simbolos: list[str]) -> dict[str, float]:
    """`tick_value / tick_size` de cada símbolo: el valor en divisa de cuenta de
    una unidad de precio por lote.

    Es la referencia contra la que se comprueba el beneficio que reporta el
    arnés. Un símbolo sin especificación se omite del mapa, y el que lo usa lo
    trata como "no comprobable" en vez de asumir 1.
    """
    import MetaTrader5 as mt5

    mt5.initialize(path=str(t.exe))
    try:
        out = {}
        for s in simbolos:
            mt5.symbol_select(s, True)
            i = mt5.symbol_info(s)
            if i and i.trade_tick_size and i.trade_tick_value:
                out[s] = i.trade_tick_value / i.trade_tick_size
        return out
    finally:
        mt5.shutdown()


def deposito_para(t: terminal.Terminal,
                  patas: list[tuple[str, float, float]],
                  defecto: float = DEPOSITO,
                  crecimiento: float = 1.0) -> tuple[float, str]:
    """Depósito con el que los lotes de la etapa 2 caen lejos del mínimo.

    EL PROBLEMA QUE RESUELVE
        Nuestros símbolos sembrados llevan contrato 100; los reales del bróker,
        100.000. Con 100.000 de depósito, el 50% de la equity en un yen cruzado
        a 83 pide 0,006 lotes, por debajo del mínimo de 0,01 — y el arnés lo
        sube al mínimo y lo registra.

        Medido: en cinco de los seis pares, entre el 96% y el 100% de las patas
        de la etapa 2 acabaron en el lote mínimo, con la razón entre patas
        derrumbada de 1,50 a valores entre 0,57 y 1,68. Esa corrida no mide la
        estrategia; mide el lote mínimo (decisions/0108).

    POR QUÉ SE PUEDE CAMBIAR EL DEPÓSITO
        Las métricas son invariantes de escala y el `expectancy` se normaliza
        después, igual que ya hacía `terminal.ini_tester` al descartar los 100
        de VectorBT. Spread, swap y comisión son proporcionales al nocional, así
        que subir el depósito NO abarata las operaciones.

    EL LOTE CRECE CON LA EQUITY, Y EL TECHO NO LO SABÍA
        El arnés dimensiona al porcentaje de la equity ACTUAL, que compone. Un
        depósito elegido con el precio mediano deja lotes correctos al principio
        y demasiado grandes al final: `CALE_xtiusd_1h_05159459` más que dobló su
        equity y 36 de sus 208 operaciones toparon el lote máximo.

        `crecimiento` es el múltiplo de equity que se espera alcanzar —el
        `1 + retorno` de la etapa 1 sirve, porque es la misma estrategia sobre
        los mismos datos— y encoge el techo en esa proporción. Usar un resultado
        de la etapa 1 para DIMENSIONAR la 2 no contamina nada: no toca ninguna
        señal, solo elige el tamaño de la cuenta.

    `patas` es una lista de (símbolo del bróker, fracción de la equity, precio
    de referencia). Devuelve el depósito y un aviso vacío si se pudo satisfacer.
    """
    import MetaTrader5 as mt5

    mt5.initialize(path=str(t.exe))
    try:
        minimos, maximos = [], []
        for simbolo, fraccion, precio in patas:
            mt5.symbol_select(simbolo, True)
            info = mt5.symbol_info(simbolo)
            if info is None or precio <= 0 or fraccion <= 0:
                return defecto, f"sin especificación de {simbolo}"
            # `tick_value / tick_size`, no `trade_contract_size`: el segundo
            # está en la divisa de COTIZACIÓN y aquí se compara contra un
            # depósito en divisa de cuenta (decisions/0112). Con el contrato,
            # JP225 —que cotiza en yenes, tiene lote máximo 250 y paso
            # entero— salía dimensionado 40 veces de más y las 381
            # operaciones de `BREA_ni225_4h_988cd6a6` acabaron clavadas en el
            # lote máximo, con el nocional al 6% de la equity en vez del 100%.
            por_lote = info.trade_contract_size
            if info.trade_tick_size and info.trade_tick_value:
                por_lote = info.trade_tick_value / info.trade_tick_size
            unidad = precio * por_lote / fraccion
            minimos.append(LOTES_MINIMOS_DESEADOS * info.volume_min * unidad)
            # La mitad del máximo, para que el otro lado del redondeo tampoco
            # tope: un lote recortado por arriba falsea igual que uno subido.
            maximos.append(info.volume_max / (2.0 * max(crecimiento, 1.0)) * unidad)
    finally:
        mt5.shutdown()

    if not minimos:
        return defecto, "sin patas"
    piso, techo = max(minimos), min(maximos)
    if piso > techo:
        # No hay depósito que deje las dos patas lejos de los dos topes. Se
        # elige el techo y se AVISA: recortar por arriba distorsiona menos que
        # subir por abajo, pero sigue sin ser la estrategia.
        return techo, (f"no hay depósito que evite los topes de lote: "
                       f"piso {piso:,.0f} > techo {techo:,.0f}")
    return piso, ""


def barras_del_broker(t: terminal.Terminal, symbol: str, timeframe: str,
                      desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.DataFrame:
    """La historia del terminal, para calcular las métricas de la etapa 2.

    Se leen del bróker y no de nuestro parquet a propósito: en la etapa 2 las
    operaciones ocurrieron sobre SUS barras, y medirlas contra las nuestras
    daría precios que nunca existieron.

    Se piden unos días de más por delante y por detrás. `copy_rates_range`
    recorta por hora exacta, y el calendario del bróker no empieza donde el
    nuestro: si la primera operación cae en una barra anterior al primer
    minuto pedido, esa barra no está en el índice y localizar su barra de
    señal revienta con un error que parece un desajuste de siembra
    (decisions/0074). El margen no añade operaciones: solo barras.
    """
    margen = pd.Timedelta(days=5)
    import MetaTrader5 as mt5

    periodos = {"15min": mt5.TIMEFRAME_M15, "30min": mt5.TIMEFRAME_M30,
                "1h": mt5.TIMEFRAME_H1, "2h": mt5.TIMEFRAME_H2,
                "4h": mt5.TIMEFRAME_H4}
    mt5.initialize(path=str(t.exe))
    try:
        mt5.symbol_select(symbol, True)
        crudo = mt5.copy_rates_range(symbol, periodos[timeframe],
                                     (desde - margen).to_pydatetime(),
                                     (hasta + margen).to_pydatetime())
    finally:
        mt5.shutdown()
    if crudo is None or not len(crudo):
        return pd.DataFrame()
    d = pd.DataFrame(crudo)
    d["time"] = pd.to_datetime(d.time, unit="s")
    d = d.set_index("time").rename(columns={"tick_volume": "volume"})
    return d[["open", "high", "low", "close", "volume"]]
