"""Driver del terminal: compilar con MetaEditor y correr el Strategy Tester.

Fuente: decisions/0059.

POR QUÉ NO SE USA LA LIBRERÍA `MetaTrader5`
    No puede correr el Strategy Tester ni crear símbolos personalizados. Solo
    expone datos y trading en vivo (`copy_rates_*`, `order_send`,
    `history_deals_get`). Así que el backtest se lanza por línea de comandos
    —`terminal64.exe /config:<ini>`— y la siembra desde un script MQL5 dentro
    del terminal. La librería queda para leer historia y verificar la siembra.

EL TERMINAL ES UN PARÁMETRO EXPLÍCITO, NUNCA SE DESCUBRE SOLO
    Hay varias instalaciones en la máquina y dos corridas contra brókers
    distintos no son comparables. `terminales_instalados()` existe para
    enumerarlas y elegir a sabiendas, no para elegir por vos.

EL REPO ES LA FUENTE DE VERDAD DEL MQL5
    `instalar_fuentes` copia `mql5/` a la carpeta de datos antes de compilar. No
    se edita nunca en la carpeta de datos: ahí los cambios no están versionados
    y se pierden al reinstalar el terminal.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

# Modelo de ejecución del tester. 0 = cada tick, 1 = OHLC de un minuto,
# 2 = solo aperturas, 3 = cálculo matemático, 4 = ticks reales.
#
# Solo aperturas es la semántica exacta del motor propio: la señal se decide con
# la barra cerrada y se ejecuta en la apertura de la siguiente. Con cualquier
# otro modelo el EA vería precios intrabarra que el motor de Python nunca vio.
MODELO_SOLO_APERTURAS = 2

PERIODOS_MQL5 = {
    "15min": "M15",
    "30min": "M30",
    "1h": "H1",
    "2h": "H2",
    "4h": "H4",
}

FORMATO_FECHA_MT5 = "%Y.%m.%d"

# Decimales fijos: MQL5 lee los parámetros con StringToDouble, que interpreta
# "1e-05" como 1.
_DECIMALES = 10


@dataclass(frozen=True)
class Terminal:
    nombre: str
    exe: Path
    metaeditor: Path
    datos: Path

    @property
    def archivos(self) -> Path:
        """Donde el EA deja sus CSV (`FileWrite` sin FILE_COMMON)."""
        return self.datos / "MQL5" / "Files"

    @property
    def comun(self) -> Path:
        """`Common/Files`, la única carpeta que ven terminal y agentes del tester.

        El agente corre aislado en `Tester/Agent-.../MQL5/Files` y **no ve**
        `MQL5/Files` del terminal: un EA que lea de ahí falla con error 5004 sin
        más diagnóstico que el log (decisions/0074).
        """
        return self.datos.parent / "Common" / "Files"

    def verificar(self) -> "Terminal":
        for etiqueta, ruta in (("terminal64.exe", self.exe), ("MetaEditor64.exe", self.metaeditor)):
            if not Path(ruta).exists():
                raise FileNotFoundError(f"{etiqueta} no está en {ruta}")
        return self


def terminales_instalados() -> list[Terminal]:
    """Enumera las instalaciones, emparejando cada una con su carpeta de datos.

    El emparejamiento sale de `origin.txt`, que MetaTrader escribe dentro de la
    carpeta de datos con la ruta del ejecutable que la creó. Está en UTF-16.
    """
    raiz_datos = Path(os.environ.get("APPDATA", "")) / "MetaQuotes" / "Terminal"
    if not raiz_datos.exists():
        return []

    salida = []
    for carpeta in raiz_datos.iterdir():
        origen = carpeta / "origin.txt"
        if not (carpeta / "MQL5").is_dir() or not origen.exists():
            continue
        try:
            instalacion = Path(origen.read_text(encoding="utf-16").strip())
        except (UnicodeError, OSError):
            continue
        exe = instalacion / "terminal64.exe"
        if not exe.exists():
            continue
        salida.append(
            Terminal(
                nombre=instalacion.name,
                exe=exe,
                metaeditor=instalacion / "MetaEditor64.exe",
                datos=carpeta,
            )
        )
    return sorted(salida, key=lambda t: t.nombre)


def elegir(nombre: str) -> Terminal:
    """El terminal cuyo nombre de instalación coincide. Exacto, no aproximado."""
    disponibles = terminales_instalados()
    for t in disponibles:
        if t.nombre == nombre:
            return t.verificar()
    conocidos = ", ".join(t.nombre for t in disponibles) or "ninguno"
    raise LookupError(f"no hay un terminal llamado {nombre!r}. Instalados: {conocidos}")


def instalar_fuentes(terminal: Terminal, raiz_mql5: Path) -> Path:
    """Copia `mql5/` del repo a la carpeta de datos del terminal."""
    destino = Path(terminal.datos) / "MQL5"
    for sub in sorted(Path(raiz_mql5).iterdir()):
        if sub.is_dir():
            shutil.copytree(sub, destino / sub.name, dirs_exist_ok=True)
        else:
            shutil.copy2(sub, destino / sub.name)
    return destino


def compilar(terminal: Terminal, mq5_relativo: str, timeout: int = 180) -> str:
    """Compila un .mq5 ya instalado. Devuelve el log; levanta si hay errores."""
    fuente = Path(terminal.datos) / "MQL5" / mq5_relativo
    log = fuente.with_suffix(".log")
    subprocess.run(
        [str(terminal.metaeditor), f"/compile:{fuente}", f"/log:{log}"],
        capture_output=True,
        timeout=timeout,
        check=False,  # MetaEditor devuelve el número de errores como código
    )
    # MetaEditor escribe el log en UTF-16 y sin él no hay diagnóstico posible.
    texto = log.read_text(encoding="utf-16", errors="replace") if log.exists() else ""
    if "error" in texto.lower() and "0 error" not in texto.lower():
        raise RuntimeError(f"la compilación de {mq5_relativo} falló:\n{texto}")
    return texto


def ini_tester(
    *,
    experto: str,
    simbolo: str,
    timeframe: str,
    desde: pd.Timestamp,
    hasta: pd.Timestamp,
    informe: str,
    parametros: dict,
    deposito: float = 100_000.0,
    divisa: str = "USD",
    apalancamiento: str = "1:500",
) -> str:
    """El `.ini` que consume `terminal64.exe /config:`.

    EL DEPÓSITO NO PUEDE SER 100 AUNQUE VECTORBT USE 100
        Con 100 de capital, el lote al 100% del nocional redondea a cero: oro a
        2.000 con contrato de 100 unidades da 0,0005 lotes y el mínimo del
        símbolo es 0,01. El EA no abriría ninguna operación y el port parecería
        roto.

        Así que MT5 opera con un depósito realista y la comparación se normaliza
        después, con `metricas.normalizar_al_capital_base`. Todas las razones
        —Sharpe, drawdown, retorno total— son invariantes de escala; el
        `expectancy`, que es absoluto, es el único que necesita el reescalado, y
        por eso se hace explícitamente en vez de confiar en que no importe.
    """
    if timeframe not in PERIODOS_MQL5:
        raise ValueError(
            f"Timeframe no soportado: {timeframe!r}. Usar {tuple(PERIODOS_MQL5)}."
        )

    lineas = [
        "[Tester]",
        f"Expert={experto}",
        f"Symbol={simbolo}",
        f"Period={PERIODOS_MQL5[timeframe]}",
        f"Model={MODELO_SOLO_APERTURAS}",
        f"FromDate={desde.strftime(FORMATO_FECHA_MT5)}",
        f"ToDate={hasta.strftime(FORMATO_FECHA_MT5)}",
        f"Deposit={deposito:.2f}",
        f"Currency={divisa}",
        f"Leverage={apalancamiento}",
        # 0 = un backtest. Con 1 correría el espacio de parámetros entero.
        "Optimization=0",
        "ExecutionMode=0",
        f"Report={informe}",
        "ReplaceReport=1",
        # Sin esto la corrida queda esperando a que alguien cierre el terminal.
        "ShutdownTerminal=1",
        "",
        "[TesterInputs]",
    ]
    lineas += [f"{clave}={_valor(v)}" for clave, v in parametros.items()]
    return "\n".join(lineas) + "\n"


def _valor(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (pd.Timestamp, datetime, date)):
        # Un input `datetime` se pasa en segundos epoch. La sintaxis
        # `D'2018.05.10'` es de codigo MQL5, no del ini: el terminal la acepta
        # sin protestar, la convierte en 0 y el EA descarta todas las barras
        # por quedar fuera de ventana (decisions/0074).
        return str(int(pd.Timestamp(v).timestamp()))
    if isinstance(v, float):
        return f"{v:.{_DECIMALES}f}".rstrip("0").rstrip(".") or "0"
    return str(v)


def ini_script(*, script: str, simbolo: str, timeframe: str, parametros: dict) -> str:
    """El `.ini` que hace que el terminal ejecute un script al arrancar.

    Hace falta porque la librería `MetaTrader5` de Python **no puede crear
    símbolos personalizados**: solo expone datos y trading en vivo. La siembra
    se hace desde MQL5, y sin esto habría que arrastrar el script a un gráfico
    a mano cada vez (decisions/0074).

    `ShutdownTerminal=1` cierra el terminal al acabar, igual que en el tester:
    sin eso la llamada queda esperando indefinidamente.
    """
    if timeframe not in PERIODOS_MQL5:
        raise ValueError(
            f"Timeframe no soportado: {timeframe!r}. Usar {tuple(PERIODOS_MQL5)}.")

    lineas = [
        "[StartUp]",
        f"Script={script}",
        f"Symbol={simbolo}",
        f"Period={PERIODOS_MQL5[timeframe]}",
        "ShutdownTerminal=1",
    ]
    if parametros:
        lineas.append(f"ScriptParameters={script}.set")
    return "\n".join(lineas) + "\n"


def escribir_set(terminal: Terminal, nombre: str, parametros: dict) -> Path:
    """Guarda los parámetros de un script donde el terminal los busca.

    `ScriptParameters` nombra un `.set` dentro de `MQL5/Presets`, no un archivo
    suelto: pasarle una ruta absoluta no funciona y el script arranca con sus
    valores por defecto, en silencio.
    """
    destino = terminal.datos / "MQL5" / "Presets" / f"{nombre}.set"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        "\n".join(f"{k}={_valor(v)}" for k, v in parametros.items()) + "\n",
        encoding="utf-8")
    return destino


def cerrar_si_esta_abierto(terminal: Terminal, espera: float = 15.0) -> bool:
    """Cierra el terminal si hay una instancia viva. Devuelve si cerró alguna.

    Hace falta antes de cada corrida: si el terminal ya está abierto, lanzar
    `terminal64.exe /config:` **no arranca nada** — el ejecutable solo avisa a
    la instancia existente y sale con código 0 en cero segundos, así que la
    corrida parece haber terminado cuando no llegó a empezar.

    La trampa habitual: `MetaTrader5.initialize()` de la librería de Python
    **abre** el terminal, y `shutdown()` solo desconecta el cliente — no lo
    cierra. Una verificación de datos deja el terminal vivo y la corrida
    siguiente falla en silencio (decisions/0074).
    """
    import time

    exe = str(Path(terminal.exe).resolve())
    # PowerShell y no `wmic`: wmic ya no viene en Windows 11, y `tasklist` no
    # da la ruta del ejecutable, que es lo unico que distingue una instalacion
    # de otra cuando hay varias.
    consulta = (
        f"Get-Process terminal64 -ErrorAction SilentlyContinue | "
        f"Where-Object {{ $_.Path -eq '{exe}' }} | "
        f"Select-Object -ExpandProperty Id")
    salida = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", consulta],
        capture_output=True, text=True, check=False).stdout
    pids = [l.strip() for l in salida.splitlines() if l.strip().isdigit()]
    if not pids:
        return False

    for pid in pids:
        subprocess.run(["taskkill", "/PID", pid, "/T", "/F"],
                       capture_output=True, check=False)

    limite = time.time() + espera
    while time.time() < limite:
        vivo = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", consulta],
            capture_output=True, text=True, check=False).stdout
        if not [l for l in vivo.splitlines() if l.strip().isdigit()]:
            return True
        time.sleep(0.5)
    return True


def correr_script(terminal: Terminal, ini: Path, timeout: int = 900) -> None:
    """Lanza el terminal para que ejecute un script y espera a que cierre."""
    cerrar_si_esta_abierto(terminal)
    subprocess.run(
        [str(terminal.exe), f"/config:{Path(ini).resolve()}"],
        capture_output=True, timeout=timeout, check=False)


def correr_tester(terminal: Terminal, ini: Path, timeout: int = 3600) -> None:
    """Lanza el Strategy Tester y espera a que termine."""
    cerrar_si_esta_abierto(terminal)
    subprocess.run(
        [str(terminal.exe), f"/config:{Path(ini).resolve()}"],
        capture_output=True,
        timeout=timeout,
        check=False,
    )
