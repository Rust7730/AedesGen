# Especificación formal del modelado de AedesGen (adenda y correcciones CoVe)

Fecha: 2026-11-30 · Estado: borrador para aprobación  
Documento base: [AedesGen_modelado_del_sistema.pdf](../AedesGen_modelado_del_sistema.pdf) (§§1–17)  
Relacionado: [2026-11-30-knowledge-graph-design.md](./2026-11-30-knowledge-graph-design.md)

## 1. Propósito

Este documento complementa y formaliza `Docs/AedesGen_modelado_del_sistema.pdf`. Resuelve las
inconsistencias matemáticas, ambigüedades de unidades y casos borde detectados durante la
verificación CoVe, de modo que tanto la implementación (`aedesgen/`) como el Knowledge Graph (`kg/`)
y la defensa ante el jurado se basen en una especificación única y sin contradicciones.

---

## 2. Resumen de correcciones respecto al PDF

| # | Sección PDF | Problema detectado | Resolución adoptada |
|---|---|---|---|
| 1 | §7 vs. §9 | §7 dice que el químico que sale de la rejilla cuenta como desperdicio, pero $D$ en §9 solo sumaba celdas interiores | Se acumula la exposición fugada $E_{\text{fuga}}$ en el borde y se incluye en $D$ como riesgo $R = 0$ |
| 2 | §7 y §14 | Con esquema explícito aditivo y $r = 0.25$, $-\lambda\Delta t C_c^t$ produce concentraciones negativas y error respecto a $\exp(-\lambda t)$ | Se adopta decaimiento multiplicativo $e^{-\lambda\Delta t}$ sobre el paso de difusión ($r \le 0.25$ suficiente y decaimiento exacto) |
| 3 | §10 y §11 | $v_i$ en $P = 1/(1 + 10\sum v_i)$ no tenía fórmula y mezclaba litros con MXN | Se definen violaciones relativas adimensionales respecto a $V_{\text{tanque}}$, $Q_{\max}$ y $B$ |
| 4 | §6, §7, §8 | Faltaban unidades canónicas, valores iniciales de $\Delta t$ y $D$, y horizonte $t_{\max}$ tras $h_{\text{fin}}$ | Se fijan unidades SI/L, $\Delta t$ por estabilidad, $D$ configurable y cola de simulación $t_{\text{cola}} = 30\text{ min}$ |
| 5 | §6 | Sin regla para tramo que excede $h_{\text{fin}}$ ni para nodos con $m = 0$ salidas | No se inicia un tramo que supere $h_{\text{fin}}$; si $m = 0$ la ruta termina limpiamente en ese nodo |
| 6 | §3 y §4 | Sin definición de $\text{agua}_c$/$\text{criaderos}_c$ ni renormalización de $w$ si falta capa opcional | Se especifican las transformaciones a $[0,1]$ y la renormalización de $w$ para mantener $\sum w = 1$ |
| 7 | §7 | $C_c^t$ alternaba entre "cantidad" (L) y "concentración" | Se fija $C_c^t$ como concentración superficial ($\text{L/m}^2$) para que $\kappa$ sea invariante a $\Delta x$ |
| 8 | §6, §11, §12 | Recorte a $[0,1)$ para $g$ y colisión del símbolo $k$ | Recorte a $[0, 1-\varepsilon]$ + `min(floor(g·m), m-1)`; tamaño de torneo renombrado a $k_{\text{torneo}} = 3$ |
| 9 | §14 vs. §16 | §16 menciona pruebas de aptitud, ausentes en §14 | Se añaden las pruebas unitarias de aptitud y penalización en §8 de este documento |

---

## 3. Mapa de riesgo y capas (§3 y §4)

Para cada celda $c$ de la rejilla de lado $\Delta x$ (por defecto $\Delta x = 25\text{ m}$):

$$R_c = w_1 \cdot \text{río}_c + w_2 \cdot \text{agua}_c + w_3 \cdot \text{población}_c + w_4 \cdot \text{criaderos}_c \in [0, 1]$$

- **Ríos ($\text{río}_c$):** $\text{río}_c = \exp(-d_c / \ell)$, donde $d_c$ es la distancia euclidiana del centroide de la celda $c$ al río o arroyo más cercano (en metros) y $\ell = 150\text{ m}$ (configurable).
- **Cuerpos de agua ($\text{agua}_c$):** $\text{agua}_c = \exp(-d_{\text{agua},c} / \ell_{\text{agua}})$ (con $\ell_{\text{agua}} = \ell$ por defecto), donde $d_{\text{agua},c} = 0$ si la celda intersecta un cuerpo de agua. Queda en $[0, 1]$ por construcción.
- **Población ($\text{población}_c$):** densidad poblacional proyectada a la celda desde las manzanas del Censo INEGI, normalizada a $[0, 1]$ dividiendo entre el máximo (o percentil 99 recortado a $1$ para evitar que un atípico aplaste el mapa).
- **Criaderos ($\text{criaderos}_c$, opcional):** distancia exponencial $\exp(-d_{\text{criadero},c} / \ell_{\text{criadero}})$ o densidad de criaderos (llanteras, panteones, basureros) normalizada a $[0, 1]$.
- **Renormalización de pesos cuando falta una capa opcional:** con todas las capas presentes, $w = (0.4, 0.2, 0.3, 0.1)$. Si en una ciudad no se dispone de la capa de criaderos, se fija $w_4 = 0$ y los pesos activos se renormalizan:
  $$w_i' = \frac{w_i}{w_1 + w_2 + w_3}, \quad i \in \{1, 2, 3\}, \qquad \sum w_i' = 1$$
- **Validación previa:** se exige $\sum_c R_c > 0$ al cargar una ciudad; si el mapa de riesgo fuera idénticamente cero, el cargador lanza error de datos antes de ejecutar el AG.

---

## 4. Unidades canónicas, grafo y decodificador (§5 y §6)

### 4.1 Unidades internas
Para evitar errores de conversión entre el grafo, el simulador y los objetivos:
- Longitudes de aristas y celdas ($L$, $\Delta x$): **metros (m)**. Cuando se multiplican por $q_k$ (L/km) o $c_{\text{km}}$ (MXN/km), se usa explícitamente $L_{\text{km}} = L / 1000$.
- Tiempos ($h_k$, $h_{\text{ini}}$, $h_{\text{fin}}$, $\Delta t$): **segundos (s)** (en interfaz y salidas se formatean como `HH:MM`).
- Velocidad de operación ($v$): **m/s** (supuesto inicial configurable: $15\text{ km/h} \approx 4.17\text{ m/s}$).
- Dosis ($q_k$): **L/km**; volúmenes ($Q$, $V_{\text{tanque}}$): **litros (L)**; costos ($K$, $B$): **MXN**.

### 4.2 Casos borde del decodificador
1. **Recorte de $g_{k,j} \in [0, 1)$:** tras cruza BLX-$\alpha$ y mutación gaussiana, cada gen $g_{k,j}$ se recorta a $[0,\; 1 - \varepsilon]$ (en Python: `np.clip(g, 0.0, np.nextafter(1.0, 0.0))`) y la selección de índice se protege como `min(int(np.floor(g * m)), m - 1)`.
2. **Corte estricto en $h_{\text{fin}}$:** estando en una esquina en el instante $t$, si el tramo elegido tiene duración $\Delta t_{\text{tramo}} = L / v$ y $t + \Delta t_{\text{tramo}} > h_{\text{fin}}$, **no se inicia ese tramo** y la ruta termina en la esquina actual. Así toda ruta usa aristas completas y cumple $t_{\text{fin}} \le h_{\text{fin}}$ por construcción.
3. **Nodos sin salida permitida ($m = 0$):** en grafos dirigidos recortados por un polígono puede existir un nodo con grado de salida 0. Si al llegar a una esquina $m = 0$ (incluso permitiendo vuelta en U), la ruta termina limpiamente en ese nodo sin error. Como buena práctica al cargar la ciudad (§5), se conserva la componente fuertemente conexa más grande del grafo vial (cuando sea representativa) para minimizar callejones sin salida artificiales del recorte.
4. **Longitud efectiva $L_k$:** $L_k$ es la suma de las longitudes de los tramos **efectivamente recorridos** por la unidad activa $k$ (puede ser $0$ si $h_k$ está muy cerca de $h_{\text{fin}}$, o menor a $n$ tramos).

---

## 5. Simulador de concentración y exposición (§7 y §8)

### 5.1 Concentración superficial e invarianza a $\Delta x$
$C_c^t$ representa la **concentración superficial** de insecticida en la celda $c$ en el paso $t$, en **$\text{L/m}^2$**. Cuando una unidad deposita $\Delta V$ litros en la celda $c$ durante el paso $t$, su aporte es:

$$A_c^t = \frac{\Delta V}{\Delta x^2} \quad [\text{L/m}^2]$$

De este modo, la exposición acumulada $E_c = \sum_t C_c^t \cdot \Delta t$ tiene unidades de $\text{L}\cdot\text{s/m}^2$ y la constante de mortalidad $\kappa$ (calibrada con la dosis de etiqueta) permanece **invariante** aunque el usuario cambie el tamaño de celda $\Delta x$.

### 5.2 Ecuación de actualización y estabilidad
En cada paso de tiempo $\Delta t$ se aplica difusión explícita 2D seguida de decaimiento exponencial exacto y el aporte del paso:

$$C_c^{t+1} = \left[C_c^t + r \left(\sum_{u \in \mathcal{N}_4(c)} C_u^t - 4 C_c^t\right)\right] \cdot e^{-\lambda \Delta t} + A_c^t$$

donde:
- $r = \dfrac{D \cdot \Delta t}{\Delta x^2}$ con **condición de estabilidad $r \le 0.25$** (necesaria y suficiente para no negatividad y estabilidad al separar el factor $e^{-\lambda\Delta t}$).
- *(Nota de compatibilidad)*: si en alguna variante se usara la forma aditiva del PDF ($-\lambda\Delta t C_c^t$), la condición estricta de no negatividad es $4r + \lambda\Delta t \le 1$.
- **Valores iniciales configurables:** $\Delta x = 25\text{ m}$, $D = 5\text{ m}^2/\text{s}$, $\Delta t = 10\text{ s}$ (da $r = 5 \cdot 10 / 25^2 = 0.08 \le 0.25$), $\lambda = 1/600\text{ s}^{-1}$ (vida media $\ln(2)/\lambda \approx 6.93\text{ min}$). Los mapas y el video de salida (§13) se muestrean cada minuto ($60\text{ s}$, es decir, cada 6 pasos de $\Delta t = 10\text{ s}$).
- **Decaimiento exacto:** con $A_c^t = 0$ y frontera cerrada, la masa total $\sum_c C_c^t \Delta x^2$ decae exactamente como $\exp(-\lambda t)$, cumpliendo la prueba analítica de §14 sin error de discretización.

### 5.3 Horizonte temporal de simulación ($t_{\max}$)
La simulación corre desde $t_{\text{ini}} = \min_{k\text{ activa}} h_k$ hasta:

$$t_{\max} = h_{\text{fin}} + t_{\text{cola}}$$

con $t_{\text{cola}} = 30\text{ min} = 1800\text{ s}$ (configurable; equivale a $\approx 4.3$ vidas medias, donde $e^{-\lambda t_{\text{cola}}} < 0.05$). Esto garantiza que el químico aplicado cerca de $h_{\text{fin}}$ desarrolle su difusión y exposición completas sin introducir un sesgo artificial contra horarios tardíos.

---

## 6. Desperdicio con frontera abierta, penalización y aptitud (§9, §10 y §11)

### 6.1 Frontera abierta y desperdicio $D$
Con frontera abierta, en cada paso $t$ una celda $c$ perteneciente al borde de la rejilla con $m_{\text{ext}}(c) \in \{1, 2\}$ vecinos fuera del dominio pierde hacia el exterior la concentración:

$$F_{\text{borde}}^t = r \cdot e^{-\lambda\Delta t} \sum_{c \in \text{borde}} m_{\text{ext}}(c)\, C_c^t$$

Acumulando la exposición fugada equivalente $E_{\text{fuga}} = \sum_t F_{\text{borde}}^t \cdot \Delta t$ (que actúa como químico depositado fuera del área de interés, con riesgo $R = 0$), el desperdicio se define como:

$$D = \frac{\sum_c E_c (1 - R_c) + E_{\text{fuga}}}{\sum_c E_c + E_{\text{fuga}}} \in [0, 1]$$

- Si $\sum_c E_c + E_{\text{fuga}} = 0$, se define $D = 0$, $\hat{E} = 0$ y $f = 0$ (sin división entre cero).
- Esta definición mantiene $D \in [0, 1]$ y cumple literalmente §7: todo químico que sale de la rejilla cuenta como desperdicio puro ($R = 0$).

### 6.2 Penalización normalizada $P$
Para el conjunto factible $F = \{x \in X \mid q_k L_{k,\text{km}} \le V_{\text{tanque}}\;\forall k\text{ activa};\; Q(x) \le Q_{\max};\; K(x) \le B\}$, las violaciones $v_i$ se definen como **excesos relativos adimensionales**:

$$v_{\text{tanque},k} = \max\!\left(0,\; \frac{q_k L_{k,\text{km}} - V_{\text{tanque}}}{V_{\text{tanque}}}\right) \quad \forall k\text{ activa}$$

$$v_Q = \max\!\left(0,\; \frac{Q - Q_{\max}}{Q_{\max}}\right), \qquad v_K = \max\!\left(0,\; \frac{K - B}{B}\right)$$

$$P = \frac{1}{1 + 10 \left(\sum_{k\text{ activa}} v_{\text{tanque},k} + v_Q + v_K\right)} \in (0, 1]$$

Con esto, todas las violaciones son adimensionales y comparables (un exceso del 10 % en tanque, insecticida total o presupuesto produce el mismo incremento $v = 0.1$), y $P = 1 \iff x \in F$ (en implementación con tolerancia numérica relativa `1e-12` para absorber error de suma en punto flotante cuando un tanque se agota exactamente en $V_{\text{tanque}}$).

### 6.3 Función de aptitud
$$f = \hat{E} \cdot \frac{1}{1 + Q / Q_{\text{ref}}} \cdot \frac{1}{1 + W} \cdot \frac{1}{1 + K / K_{\text{ref}}} \cdot P \in [0, 1]$$

donde $Q_{\text{ref}} = 100\text{ L}$ y $K_{\text{ref}} = 10\cdot c_{\text{unidad}}$ ($15\,000\text{ MXN}$ por defecto) son **escalas fijas de referencia** desacopladas de las cotas de factibilidad $Q_{\max}$ y $B$ (las cuales actúan exclusivamente en la penalización $P$). Esto permite ajustar límites operativos sin distorsionar las pendientes de compromiso entre objetivos y conserva la invarianza ante cambio de moneda.

---

## 7. Notación del algoritmo genético (§12)

Para evitar la colisión del símbolo $k$ (usado como índice de unidad $k \in \{1, \dots, U\}$ en §§6, 9 y 11), el tamaño del torneo en §12 se denota **$k_{\text{torneo}} = 3$**.

---

## 8. Pruebas unitarias de aptitud y penalización (§14 y §16)

Para alinear §14 (Validación) con §16 (`pytest`: *"Pruebas del simulador, del decodificador y de la aptitud"*) y el nodo `pruebas_aptitud` del KG (A4), el conjunto de pruebas debe verificar:

1. **Rango y factibilidad:** para cualquier solución factible $x \in F$, $P = 1$, $\hat{E} \in [0,1]$, $D \in [0,1]$ y $f \in [0,1]$.
2. **Caso borde sin exposición:** cuando $\sum_c E_c + E_{\text{fuga}} = 0$, el cálculo retorna $D = 0$, $\hat{E} = 0$ y $f = 0$ sin `ZeroDivisionError` ni `NaN`.
3. **Monotonicidad e invarianza de escala de $P$:** violar cualquiera de $V_{\text{tanque}}$, $Q_{\max}$ o $B$ produce estrictamente $P < 1$; multiplicar $c_{\text{unidad}}$, $c_{\text{km}}$ y $B$ (y $K_{\text{ref}}$ si se fijó explícitamente) por una constante positiva (cambio de moneda) no altera $v_K$, $P$ ni $f$.
4. **Frontera abierta en $D$:** el químico que escapa por el borde incrementa $D$ exactamente igual que si se hubiera quedado en una celda interior con $R_c = 0$.

---

## 9. Correcciones de la revisión del 2026-12-02

| # | Problema | Corrección |
|---|---|---|
| 1 | κ y el rango de dosis $q$ se fijaban por separado ($\kappa = 1$ en el simulador y $500$ en la interfaz). Con $\kappa = 500$ cualquier ruta aleatoria eliminaba ≈ 98 % del riesgo y el AG solo minimizaba costo | `EtiquetaInsecticida` es la fuente única: $q_{\text{etiqueta}} = \text{tasa}_{\text{L/ha}} \cdot \text{ancho}_{\text{m}} / 10$ [L/km], $q \in [0.5, 1.5] \cdot q_{\text{etiqueta}}$ y $\kappa$ = `calibrar_kappa`(tasa / 10 000 L/m², mortalidad de etiqueta) |
| 2 | El top 3 podía repetir el mismo individuo | Archivo de toda la corrida indexado por la firma de rutas (calles recorridas por unidad); el top 3 son las 3 mejores firmas distintas |
| 3 | `esquina_mas_cercana` ordenaba todos los nodos en cada llamada | Índice vectorizado precalculado por grafo (NumPy), con el mismo desempate determinista por `str(id)` |
| 4 | La búsqueda aleatoria usaba 20 evaluaciones contra miles del AG | `ResultadoAG.evaluaciones` registra el presupuesto; `evaluar_linea_base_aleatoria(..., resultado_ag=res)` usa exactamente ese número |
| 5 | Etiqueta supuesta provisional (`0.2 L/ha`, `κ ≈ 190`) | Sustituida por la etiqueta oficial en México de **Aqua K-Othrine® EW 20** (Deltametrina 2.0 % EW, COFEPRIS `RSCO-URB-INAC-119-340-337-02`, CENAPRECE / NOM-032-SSA2-2014): tasa = `0.7 L/ha`, franja = `50 m` ($q_{\text{etiqueta}} = 3.5\text{ L/km}$, $q \in [1.75, 5.25]\text{ L/km}$), mortalidad = `90 %` $\implies \kappa \approx 54.37\text{ m}^2/(\text{L}\cdot\text{s})$; cotas de mezcla ULV 1:9 ($V_{\text{tanque}} = 40\text{ L}$, $Q_{\max} = 100\text{ L}$, $c_L = 45\text{ MXN/L}$) |
| 6 | Mapa sintético de $400 \times 400\text{ m}$ demasiado pequeño (rutas aleatorias eliminaban ~73 % del riesgo y una sola unidad bastaba) | Se agrega el escenario urbano `construir_colonia_urbana_1km` de **$1.2 \times 1.2\text{ km}$ ($1.44\text{ km}^2$, $13 \times 13$ esquinas, $> 30\text{ km}$ de vialidad) con 3 focos de riesgo separados** (río NO, agua + población SE, criaderos + población SO), además de calles reales de Tuxtla Gutiérrez (`Datos/tuxtla_sabinal.graphml`, 228 nodos, 522 aristas) |
| 7 | Las unidades no se coordinaban y el tanque no se vaciaba físicamente | `visitas_compartidas` se comparte entre todas las unidades activas y el decodificador descuenta `v_tanque` tramo a tramo (al vaciarse el tanque la unidad deja de rociar y termina su ruta) |
| 8 | Colisión notacional: `D` era desperdicio y coeficiente de difusión | Se renombra el desperdicio a **$W$** (*waste*), reservando **$D$** exclusivamente para el coeficiente de difusión ($\text{m}^2/\text{s}$) |
| 9 | La hora $h_k$ solo actuaba como duración, el punto de salida influía poco y solo 5 % de soluciones al azar violaba restricciones | Se añade el **perfil de actividad crepuscular** $\alpha(t) \in [0.25, 1.0]$ centrado al atardecer (18:15 h, NOM-032-SSA2-2014), una **duración máxima por ruta** (`20 min` $\approx 5\text{ km}$ por brigada) y **cotas operativas reales por colonia** ($V_{\text{tanque}} = 15\text{ L}$ sin recarga, $Q_{\max} = 25\text{ L}$, $B = 4500\text{ MXN}$), logrando ~25 % de soluciones aleatorias infactibles y +43.6 % de ganancia al elegir el pico crepuscular frente a las 17:00 h |

### Supuestos adicionales declarados para defensa
- **Concentración equivalente depositada:** $C_c^t$ modela una *concentración equivalente depositada* mediante difusión superficial 2D ($\text{L/m}^2$), no la dinámica aerodinámica tridimensional (CFD) de gotas suspendidas en el aire.
- **Interpretación de desperdicio $W \approx 0.70$–$0.75$:** incluso en la estrategia óptima, la franja efectiva ULV de $50\text{ m}$ alrededor de las vialidades y la difusión lateral depositan químico sobre calles de acceso y celdas adyacentes de riesgo intermedio ($1 - R_c > 0$), lo cual explica un piso estructural de $W$ cercano a $0.70$; el mérito del AG consiste en reducir $W$ frente al barrido y la búsqueda aleatoria mientras maximiza $\hat{E}$.
- **Mortalidad de etiqueta y actividad crepuscular:** $\kappa$ se calibra para reproducir el $90\%$ de mortalidad de etiqueta bajo actividad constante plena ($\alpha \equiv 1.0$, bioensayo en jaula NOM-032-SSA2-2014 / cota superior del pico crepuscular a las 18:15 h). Cuando `usar_actividad_crepuscular=True`, la exposición efectiva es $E_{\text{ef},c} = \sum_t \alpha(t) C_c^t \Delta t$, por lo que aplicar fuera del pico crepuscular reduce la mortalidad efectiva por debajo del $90\%$ nominal.
- **Hidrografía real en Tuxtla Gutiérrez y respaldo sintético:** el escenario real de Tuxtla carga el cauce oficial del **Río Sabinal** desde OpenStreetMap (`Datos/tuxtla_sabinal_rio.geojson`) para `capa_rio` y `mascara_rio`, combinado con los focos de `Datos/tuxtla_sabinal_focos.csv`. Si se carga un archivo vial genérico sin capa de ríos, se usa un degradado radial hacia el centro únicamente como riesgo inicial de respaldo (supuesto sintético), manteniendo `capa_rio = 0` y `mascara_rio = False`.
- **Desacoplamiento de referencias y cotas en la aptitud:** $Q_{\max}$ y $B$ actúan únicamente como cotas duras en $P$, mientras que $Q_{\text{ref}}$ y $K_{\text{ref}}$ fijan la escala de normalización en $f$, evitando que apretar los límites degrade artificialmente el incentivo a desplegar múltiples brigadas.
- **Plan de una jornada y análisis de escenarios presupuestales:** con 2 unidades, tanque de $15\text{ L}$ sin recarga y recorridos de $20\text{ min}$, un valor $\hat{E} \approx 0.35\text{–}0.45$ representa la cobertura de **una jornada operativa**, no la erradicación total de la colonia. La meta configurable $\hat{E}_{\min}$ (por defecto $50\%$) permite diagnosticar explícitamente en la interfaz y en la tabla del Top 3 (`cumple_meta`) si el plan **cumple**, es **insuficiente** bajo el presupuesto dado o resulta **infactible**, habilitando análisis de escenarios presupuestales (p. ej. $B = 3\,000, 4\,500, 6\,500\text{ MXN}$).


## 10. Codificación de rutas por preferencias (revisión lógica del 2026-12-02)

El sistema optimiza **rutas de fumigación**; la biología del mosquito entra solo como supuestos
declarados (mapa de riesgo y etiqueta del insecticida).

### 10.1 Genes por unidad (9 genes, $U$ unidades ⇒ $9U$ genes)

| Gen | Rango | Significado |
|---|---|---|
| $a$ | [0, 1] | Unidad activa si $a \ge 0.5$ (el AG decide cuántas unidades salen) |
| $x, y$ | límites del mapa | Punto de salida; se ajusta a la esquina más cercana. Cada unidad sale de donde convenga |
| $h$ | $[h_{ini}, h_{fin}]$ | Hora de salida |
| $q$ | $[q_{min}, q_{max}]$ de la etiqueta | Dosis en L/km |
| $w_{riesgo}$ | [0, 1] | Cuánto prefiere calles de mayor riesgo |
| $w_{evitar}$ | [0, 1] | Cuánto evita repetir calles ya recorridas |
| $\theta$ | $[0, 2\pi)$ | Dirección preferida del recorrido (no es viento) |
| $umbral$ | [0, 1] | Riesgo mínimo de la calle para encender el rociado |

En cada esquina la unidad elige la salida con mayor puntaje:
$s(e) = 3\,w_{riesgo}\,\bar R(e) - w_{evitar}\,\text{visitas}(e) + 0.3\cos(\phi_e - \theta)$,
donde $\bar R(e)$ es el riesgo medio de las celdas de la calle ponderado por longitud.
La ruta continúa hasta $h_{fin}$ (ya no se corta a los 30 tramos; $n = 2000$ es solo tope de seguridad).
Si $\bar R(e) \ge umbral$ la calle se fumiga con $q \cdot L_e$ litros; si no, es **traslado** (cuenta km, no insecticida).

### 10.2 Costo

$K = N_u\,c_{unidad} + c_{km}\,L_{total}$. El insecticida ya no entra en $K$ porque es el
objetivo $Q$; incluirlo duplicaba el objetivo (correlación $Q$–$K$ de 0.96, ahora 0.25).

### 10.3 Difusión coherente con la franja

$D = \text{franja}^2\,\lambda / (16 \ln 2)$: en una vida media la nube se abre media franja.
Con franja 50 m y $\lambda = 1/600$ s⁻¹, $D \approx 0.38$ m²/s ($r = 0.006 \le 0.25$). En la interfaz
$D$ se calcula de la etiqueta; puede capturarse a mano solo para análisis de sensibilidad.

### 10.4 Salidas tipo pizarrón

- Mapa de rutas: tramo grueso = fumigando, punteado = traslado, cuadro numerado = salida,
  hora de paso cada 15 min y leyenda con hora de salida y dosis de cada unidad.
- Gráfica por celda (eje en HH:MM): tres celdas de la ruta 1 a horas distintas y una vecina a
  2 celdas; cada pico es el aporte del fumigador y la caída es pérdida por degradación y difusión.

### 10.5 Resultado de referencia (colonia urbana 1.2 × 1.2 km, 3 focos)

Población 40, 40 generaciones (1 600 evaluaciones): el AG activa 2 de 4 unidades, ambas salen
≈ 18:00 cerca de los focos, fumigan solo calles de riesgo y se trasladan entre focos.
$f = 0.198$ contra 0.174 de búsqueda aleatoria con el mismo presupuesto y 0.0003 del barrido sistemático.

### 10.6 Sin doble dosis y top 3 de planes distintos (revisión del 2026-12-03)

- **Una calle se fumiga una sola vez por jornada.** Si una unidad (u otra) vuelve a pasar por
  una calle ya rociada, ese tramo es traslado: cuenta kilómetros y tiempo, no insecticida.
- **Top 3 diverso.** Entre todo lo evaluado en la corrida, un plan entra al top 3 si, contra cada
  plan ya elegido, usa otro número de unidades o comparte a lo más el 50 % de las calles fumigadas
  (similitud de Jaccard). Si no existen 3 planes así, se completa con los siguientes mejores y la
  interfaz lo avisa.

### 10.7 Interfaz gráfica

- Vista principal: **simulación de la jornada**. Cada unidad aparece como un vehículo numerado
  que recorre sus calles a la hora simulada (estela gruesa = fumigando, punteada = traslado),
  emite humo al fumigar y la nube de insecticida $C_c^t$ se dibuja como humo gris sobre el mapa
  de riesgo y el río. Reloj, estado y tanque restante de cada unidad; reproducción con
  velocidad × 30 a × 240 y selector entre los planes del top 3.
- Aviso de diagnóstico (cumple / insuficiente / infactible) y tarjetas de indicadores.
- El AG corre en segundo plano con barra de avance y botón para detenerlo.
- Pesos del mapa de riesgo sin capa en la zona (p. ej. agua y población en Tuxtla) se desactivan.
- La resolución por defecto de la interfaz es la del modelo ($\Delta x = 25$ m, $\Delta t = 10$ s).

### 10.8 Gráfica por celda

En la simulación, clic en una celda del mapa muestra su gráfica (Ctrl + clic compara hasta 3):

- **Concentración** $C_c(t)$ con la hora actual de la reproducción y líneas en cada paso de una
  unidad fumigando por esa celda.
- **Balance acumulado** del esquema explícito, que cierra exactamente en cada paso:
  $C_c^{t+1} - C_c^t = \underbrace{A_c^t}_{\text{aporte}} + \underbrace{r\,(\Sigma N_4 - 4C_c^t)\,e^{-\lambda\Delta t}}_{\text{difusión neta}} \underbrace{- C_c^t\,(1-e^{-\lambda\Delta t})}_{\text{degradación}}$.
- Riesgo $R_c$, exposición $E_c$ y mortalidad estimada $1 - s_c$, y si la celda recibió producto
  directo, solo por difusión o nada. Se calcula solo para el plan que se está viendo, por lo que
  no afecta el tiempo del AG.

### 10.9 Presupuesto y flota («¿qué pasaría si…?»)

Ê, Q, W, K y los kilómetros de un plan no dependen de $B$, $Q_{\max}$ ni $\hat{E}_{\min}$; solo $P$,
la factibilidad, la meta y $f$ cambian. Por eso, al mover presupuesto, insecticida máximo, meta o
unidades disponibles, la interfaz vuelve a juzgar al instante los planes que el AG ya evaluó
(`reajustar_evaluacion`, `analizar_escenario`) y actualiza el aviso, los indicadores y el plan de
la simulación, sin volver a simular. Cambiar zona, pesos, etiqueta, velocidad, tanque, Δx, Δt o ℓ
sí cambia rutas o física: la interfaz lo indica y pide volver a optimizar.

La pestaña *Presupuesto y flota* muestra, para 1…U unidades disponibles, la mayor cobertura sin
pasar $Q_{\max}$, su costo y si alcanzan el dinero y la meta, y el **presupuesto mínimo para la
meta** (plan más barato con $\hat{E} \ge \hat{E}_{\min}$). *Explorar flota* corre el AG con 1…U
unidades sin topes para tener planes de todos los tamaños (en Tuxtla: 3 unidades y \$4 722 para
llegar a 50 %; con 4 se cubre 52 % y más unidades ya no mejoran con tanque de 15 L y 20 min).

### 10.10 Reparación de rutas: sin vueltas innecesarias

Antes la unidad decidía esquina por esquina sin ver más allá; rodeada de calles ya fumigadas
daba vueltas hasta agotar el tiempo (en Tuxtla, 16–19 calles repetidas por unidad y hasta 6 L
sin usar). Ahora, en cada esquina:

1. el cromosoma decide solo entre calles **pendientes** (riesgo ≥ umbral y sin fumigar);
2. si no sale ninguna, la unidad toma el **camino más corto** (Dijkstra por longitud, respetando
   sentidos) a la calle pendiente más cercana, como traslado;
3. si ninguna es alcanzable en el tiempo que le queda, **termina** (`motivo_fin`: horario,
   tanque, sin_pendientes, sin_salida), lo que ahorra km y costo.

El traslado que queda es el necesario para cruzar calles ya fumigadas. Resultado en Tuxtla
(mejor cobertura por tamaño de flota, mismas condiciones): 1 unidad 24.7 % → 30.5 %,
2 unidades 42.9 % → 47.3 %, 3 unidades 55.5 % → 54.2 % con 3 L menos; los tanques se vacían
completos en lugar de quedar con litros sin usar.

**Anticipación de un paso.** Entre las calles pendientes de una esquina se suma
`PESO_CONTINUIDAD = 1.0` a la que deja otra calle pendiente para seguir. La unidad barre tramos
continuos y deja las calles «punta» (de las que solo se sale regresando) para cuando le quedan de
paso. En la colonia urbana las vueltas en U bajaron de 15 a 6 (dos corridas) y la cobertura subió
1–2 puntos. Las que quedan son necesarias: en callejones (Tuxtla tiene 24) o cuando regresar
100 m por la misma calle es más corto que rodear la manzana (300 m); ese regreso es traslado y no
vuelve a rociar.
