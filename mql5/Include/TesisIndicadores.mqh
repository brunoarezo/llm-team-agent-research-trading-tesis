//+------------------------------------------------------------------+
//| TesisIndicadores.mqh                                             |
//| Indicadores con la semantica de pandas, no la de MQL5.           |
//|                                                                  |
//| Fuente: decisions/0059.                                          |
//|                                                                  |
//| NO USAR iATR NI iRSI EN NINGUN PORT                              |
//|   Usan suavizado de Wilder. Las estrategias aprobadas usan media |
//|   movil SIMPLE sobre el True Range y ewm(alpha=1/periodo) sobre  |
//|   el RSI. No son la misma funcion y nunca coinciden barra a      |
//|   barra. Un port que llama al indicador nativo es defectuoso     |
//|   aunque compile y de metricas parecidas.                        |
//|                                                                  |
//| ESTO ES UNA TRANSLITERACION, NO UN DISENO NUEVO                  |
//|   team_agent/mt5/indicadores_referencia.py tiene las mismas      |
//|   funciones en Python, verificadas contra la expresion exacta de |
//|   pandas en tests/mt5/test_indicadores_referencia.py.            |
//|   Si se cambia una, se cambia la otra.                           |
//+------------------------------------------------------------------+
#property strict

// MQL5 no tiene un NaN comodo, asi que se usa un centinela explicito.
// Comparar contra el con == es seguro; hacer aritmetica con el, no.
#define TESIS_VACIO DBL_MAX

bool EsVacio(const double x) { return(x >= TESIS_VACIO); }

//+------------------------------------------------------------------+
//| Series.rolling(window=periodo, min_periods=periodo).mean()       |
//+------------------------------------------------------------------+
void RollingMean(const double &valores[], const int periodo, double &salida[])
  {
   int n = ArraySize(valores);
   ArrayResize(salida, n);
   for(int i = 0; i < n; i++)
      salida[i] = TESIS_VACIO;

   for(int i = periodo - 1; i < n; i++)
     {
      double suma = 0.0;
      bool completo = true;
      for(int j = i - periodo + 1; j <= i; j++)
        {
         if(EsVacio(valores[j])) { completo = false; break; }
         suma += valores[j];
        }
      if(completo)
         salida[i] = suma / periodo;
     }
  }

//+------------------------------------------------------------------+
//| Series.rolling(...).max() y .min()                               |
//+------------------------------------------------------------------+
void RollingExtremo(const double &valores[], const int periodo,
                    const bool mayor, double &salida[])
  {
   int n = ArraySize(valores);
   ArrayResize(salida, n);
   for(int i = 0; i < n; i++)
      salida[i] = TESIS_VACIO;

   for(int i = periodo - 1; i < n; i++)
     {
      double extremo = TESIS_VACIO;
      bool completo = true;
      for(int j = i - periodo + 1; j <= i; j++)
        {
         double v = valores[j];
         if(EsVacio(v)) { completo = false; break; }
         if(EsVacio(extremo) || (mayor ? v > extremo : v < extremo))
            extremo = v;
        }
      if(completo)
         salida[i] = extremo;
     }
  }

void RollingMax(const double &v[], const int p, double &s[]) { RollingExtremo(v, p, true,  s); }
void RollingMin(const double &v[], const int p, double &s[]) { RollingExtremo(v, p, false, s); }

//+------------------------------------------------------------------+
//| Series.ewm(alpha=..., min_periods=...).mean(), con adjust=True   |
//|                                                                  |
//| OJO: NO es la recursion y = a*x + (1-a)*y. pandas usa por        |
//| defecto adjust=True, que es un cociente de dos sumas ponderadas: |
//|                                                                  |
//|     y_t = SUM (1-a)^i * x_{t-i}  /  SUM (1-a)^i                  |
//|                                                                  |
//| Se calcula llevando numerador y denominador por separado.        |
//| Portarlo como la recursion ingenua da valores distintos durante  |
//| decenas de barras, y en un RSI(2) con umbral eso mueve senales.  |
//+------------------------------------------------------------------+
void EwmMedia(const double &valores[], const double alpha,
              const int minPeriods, double &salida[])
  {
   int n = ArraySize(valores);
   ArrayResize(salida, n);

   double decaimiento = 1.0 - alpha;
   double numerador   = 0.0;
   double denominador = 0.0;
   int    vistos      = 0;

   for(int i = 0; i < n; i++)
     {
      if(EsVacio(valores[i]))
        {
         // Un vacio inicial no arranca la media ni consume ponderacion.
         salida[i] = TESIS_VACIO;
         continue;
        }
      numerador   = valores[i] + decaimiento * numerador;
      denominador = 1.0        + decaimiento * denominador;
      vistos++;
      salida[i] = (vistos >= minPeriods) ? numerador / denominador : TESIS_VACIO;
     }
  }

//+------------------------------------------------------------------+
//| True Range. La primera barra no tiene cierre previo y vale H-L.  |
//+------------------------------------------------------------------+
void TrueRange(const double &altos[], const double &bajos[],
               const double &cierres[], double &salida[])
  {
   int n = ArraySize(cierres);
   ArrayResize(salida, n);

   for(int i = 0; i < n; i++)
     {
      double rango = altos[i] - bajos[i];
      if(i == 0) { salida[i] = rango; continue; }

      double previo = cierres[i - 1];
      double a = MathAbs(altos[i] - previo);
      double b = MathAbs(bajos[i] - previo);
      salida[i] = MathMax(rango, MathMax(a, b));
     }
  }

//+------------------------------------------------------------------+
//| ATR como media movil SIMPLE del True Range. No es Wilder.        |
//+------------------------------------------------------------------+
void AtrSimple(const double &altos[], const double &bajos[],
               const double &cierres[], const int periodo, double &salida[])
  {
   double tr[];
   TrueRange(altos, bajos, cierres, tr);
   RollingMean(tr, periodo, salida);
  }

//+------------------------------------------------------------------+
//| RSI con ewm(alpha=1/periodo) sobre ganancias y perdidas.         |
//| Es el de MEAN_sp500_4h_1e45ee09; iRSI daria otro numero.         |
//+------------------------------------------------------------------+
void RsiEwm(const double &cierres[], const int periodo, double &salida[])
  {
   int n = ArraySize(cierres);
   double ganancias[], perdidas[];
   ArrayResize(ganancias, n);
   ArrayResize(perdidas,  n);

   ganancias[0] = TESIS_VACIO;
   perdidas[0]  = TESIS_VACIO;
   for(int i = 1; i < n; i++)
     {
      double delta = cierres[i] - cierres[i - 1];
      ganancias[i] = (delta > 0.0) ?  delta : 0.0;
      perdidas[i]  = (delta < 0.0) ? -delta : 0.0;
     }

   double mediaGanancia[], mediaPerdida[];
   double alpha = 1.0 / periodo;
   EwmMedia(ganancias, alpha, periodo, mediaGanancia);
   EwmMedia(perdidas,  alpha, periodo, mediaPerdida);

   ArrayResize(salida, n);
   for(int i = 0; i < n; i++)
     {
      double g = mediaGanancia[i];
      double p = mediaPerdida[i];
      if(EsVacio(g) || EsVacio(p)) { salida[i] = TESIS_VACIO; continue; }

      if(p == 0.0)
        {
         // rs infinito: pandas devuelve 100, no vacio.
         salida[i] = (g > 0.0) ? 100.0 : TESIS_VACIO;
         continue;
        }
      double rs = g / p;
      salida[i] = 100.0 - (100.0 / (1.0 + rs));
     }
  }

//+------------------------------------------------------------------+
//| Series.shift(barras): el .shift(1) de los canales de Donchian.   |
//+------------------------------------------------------------------+
void Desplazar(const double &valores[], const int barras, double &salida[])
  {
   int n = ArraySize(valores);
   ArrayResize(salida, n);
   for(int i = 0; i < n; i++)
      salida[i] = (i < barras) ? TESIS_VACIO : valores[i - barras];
  }
//+------------------------------------------------------------------+
