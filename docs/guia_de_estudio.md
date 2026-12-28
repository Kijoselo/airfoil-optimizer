# Guía de estudio

Explica qué hace cada módulo y por qué está hecho así, para que puedas defenderlo en una entrevista.

## El recorrido completo

`naca4("2412")` crea un perfil → `fit_parsec` lo convierte en 12 números → `optimize_drag` cambia esos números, reconstruye cada forma y pregunta a XFOIL cuánta resistencia tiene.

El optimizador cambia 10 de esos 12 números. Es mucho más manejable que mover 200 puntos por separado, y las curvas siempre salen suaves.

## `geometry.py`: qué es un perfil

- `Airfoil` guarda dos superficies, ambas del borde de ataque al de fuga. El orden de XFOIL solo se aplica al exportar, en `coordinates()`.
- Es una `dataclass(frozen=True)`: no se pueden reasignar sus campos. Así, una función no reemplaza por accidente los datos de un perfil que otra está usando. Los valores dentro de los arreglos de NumPy sí se podrían cambiar.
- `cosine_spacing` junta los puntos en los extremos, porque la curvatura del borde de ataque es muy alta.
- `surfaces_cross` detecta perfiles imposibles. El optimizador los descarta antes de gastar tiempo en XFOIL.

## `naca.py`: perfiles de referencia

- En `2412`, la curvatura máxima es 2 %, está al 40 % de la cuerda y el espesor es 12 %.
- El espesor se suma **perpendicular** a la línea media, no en vertical. Por eso, algunos puntos del borde de ataque pueden quedar en `x < 0`.
- La ecuación original deja abierto el borde de fuga. Para cerrarlo se cambia el último coeficiente de `-0.1015` a `-0.1036`.

## `parsec.py`: la parte principal

Cada superficie es una suma de seis términos:

`z(x) = a1·x^0.5 + a2·x^1.5 + ... + a6·x^5.5`

El término `x^0.5` da la forma redonda del borde de ataque. Cerca de `x = 0` queda `z² = 2·r·x`, y de ahí sale `a1 = √(2r)`.

**De parámetros a coeficientes** (`_solve_surface`): el radio fija `a1`. Los otros cinco salen de cinco ecuaciones:

1. altura en la cresta;
2. pendiente cero en la cresta;
3. curvatura en la cresta;
4. altura en el borde de fuga;
5. pendiente en el borde de fuga.

**De perfil a parámetros** (`fit_parsec`): se ajustan los coeficientes por mínimos cuadrados y luego se leen los parámetros en la curva. La cresta se encuentra donde la pendiente es cero; como la pendiente es `x^-0.5` por un polinomio de grado 5, basta con hallar las raíces de ese polinomio.

### La decisión que más te conviene saber explicar

La primera versión usaba el PARSEC clásico, con 11 parámetros y un solo radio. Las pruebas fallaron con los perfiles curvados. Había dos explicaciones: el optimizador se quedaba atascado o el método no podía hacerlo mejor.

Para distinguirlas, se calculó el mejor ajuste posible de cada variante:

| Perfil | Error obtenido | Mejor posible con un radio | Mejor posible con dos radios |
|---|---|---|---|
| NACA 2412 | 0,085 % | 0,085 % | 0,021 % |
| NACA 4415 | 0,221 % | 0,221 % | 0,074 % |

El ajuste ya era el mejor posible; el límite era el radio compartido. Con un radio por superficie, el error baja y el problema se vuelve lineal: no necesita valores iniciales ni puede quedarse en un mínimo local.

## `xfoil.py`: ejecutar XFOIL sin fiarse de él

XFOIL se maneja escribiendo comandos. `_script` prepara ese texto, `_run_once` ejecuta el programa en una carpeta temporal propia y `_read_polar` lee la tabla de resultados.

Al probar XFOIL a mano aparecieron tres fallos, y ninguno da un código de error útil:

| Fallo | Qué hace XFOIL | Qué hace el paquete |
|---|---|---|
| Un ángulo no converge | Lo omite en la tabla | Lo reintenta; si falla, devuelve `NaN` |
| No puede leer el perfil | Termina "bien", pero sin tabla | Lanza `XfoilError` |
| Las superficies se cruzan | Se queda calculando sin fin | Rechaza la forma antes; además hay un límite de tiempo |

Decisiones que conviene saber explicar:

- **`NaN` en vez de borrar o interpolar.** Si faltara un ángulo sin avisar, el optimizador podría premiar un perfil solo porque sus peores puntos no convergieron.
- **Ángulos positivos y negativos por separado, empezando cerca de 0°.** XFOIL usa cada solución como punto de partida de la siguiente, y los ángulos pequeños son los más fáciles.
- **El reintento se midió antes de dejarlo.** Recuperó 24 de 44 ángulos fallidos. El tope de 20° existe porque intentar llegar a 40° tardaba 28 segundos y no servía.
- **Una carpeta temporal por ejecución.** Así se pueden analizar varios perfiles a la vez sin que se pisen los archivos.

### Cuánto importa el error del borde de ataque

`examples/nose_error.py` compara el perfil original con cuatro variantes: el ajuste completo, PARSEC solo en la nariz, PARSEC solo detrás y el original con más paneles. La última indica cuánto varía XFOIL por sí mismo.

- En el NACA 2412, la resistencia cambia un 1,2 % de media y un 3 % como máximo. Casi todo viene de la nariz.
- En el NACA 4415 cambia un 2,9 % de media y un 5,5 % como máximo, y el resto de la superficie importa tanto como la nariz.
- Cambiar el número de paneles mueve la resistencia media un 0,2 % o menos.

**Consecuencia:** en el NACA 2412 el ajuste ya parece tener un 0,9 % menos de resistencia que el original, sin haber optimizado nada. Por eso el optimizador devuelve tres perfiles: el original, su ajuste PARSEC y el resultado.

## `optimize.py`: buscar una forma mejor

**El problema:** reducir la resistencia media en una o varias sustentaciones, sin bajar del espesor máximo del perfil original y, si se pide, sin pasar de un momento de cabeceo.

**Por qué a sustentación fija.** Si se fijara el ángulo, el optimizador podría reducir la resistencia simplemente sustentando menos. Un avión necesita una sustentación concreta, así que XFOIL ajusta el ángulo de cada forma para alcanzarla (`run_xfoil_at_lift`).

**Cómo busca.** La evolución diferencial mantiene un grupo de 80 formas. En cada una de las 40 generaciones las mezcla para crear otras 80 y, en cada pareja, conserva la mejor. No necesita derivadas, y eso importa porque los resultados de XFOIL tienen pequeños saltos y a veces faltan.

**Qué puntuación recibe cada forma:**

| Caso | Puntuación |
|---|---|
| Válida | Su resistencia media, cerca de 0,006 |
| Demasiado momento | 0,5 más lo que se pasa |
| XFOIL falla en alguna sustentación | 1 |
| Demasiado delgada | 2 más lo que le falta |
| Geometría imposible | 3 |

Así, una forma no válida nunca puede ganar. Sumar lo que falta o lo que sobra orienta la búsqueda hacia las válidas. Si XFOIL falla en una sola sustentación, la forma se descarta: hacer la media con las demás escondería el fallo.

### Primer intento: un solo punto

Con sustentación 0,5, la resistencia baja un 22 %, porque el flujo laminar llega al 78 % de la cuerda en el extradós en vez de al 50 %. Pero el perfil se especializa:

- con sustentación 0,2, la resistencia **sube** un 10 %;
- el momento de cabeceo casi se duplica, y equilibrarlo costaría resistencia en la cola.

### Segundo intento: varios puntos y límite de momento

Se usa la media en 0,2, 0,4, 0,6 y 0,8, y el momento no puede superar el máximo del NACA 2412 en esos puntos (0,054).

- La resistencia baja entre un 4 % y un 11 % en **todo** el rango, también en sustentaciones que la búsqueda no usó.
- El perfil termina con un 13,2 % de espesor, más que el original, aunque nadie se lo pidió.
- La media baja un 7 %, casi igual que con el perfil de un punto. Lo que se gana es regularidad y un momento normal, **no** una media menor.
- El límite de momento cuesta mucho: sin él, la media bajaría un 16 %.

**Su precio:** la sustentación máxima baja un 6 %, con sustentación 1,0 la resistencia sube un 11 %, y con Reynolds de 0,3 millones sube un 10 %.

**Un detalle que demuestra criterio:** con un límite algo más estricto, 0,053, salió un perfil ligeramente mejor. Eso no puede pasar si ambas búsquedas encuentran el óptimo exacto. Significa que el método se acerca mucho, pero no lo garantiza, y que una diferencia del 1 % entre dos búsquedas no quiere decir nada.

## Las pruebas

- **Contra datos externos:** el NACA 0012 se compara con las coordenadas publicadas por Abbott y von Doenhoff, y el NACA 2412 con la base de datos UIUC.
- **Por un camino distinto:** las pendientes y curvaturas de PARSEC se miden sobre la curva con diferencias finitas, sin reutilizar las ecuaciones que la crearon.
- **De ida y vuelta:** se crea un perfil con parámetros conocidos y el ajuste debe recuperarlos.
- **Fallos simulados:** un XFOIL falso decide qué ángulos fallan o si se cuelga, para probar cada caso sin tener el programa.
- **XFOIL real:** se compara con una sesión hecha aparte, se comprueba que un perfil simétrico dé resultados simétricos y se provoca un bloqueo de verdad.
- **Óptimo conocido:** el optimizador se prueba con funciones sencillas. Por ejemplo, si la resistencia solo depende del espesor, debe terminar justo en el espesor mínimo permitido.
- **Entradas inválidas:** un código como `2012` debe dar un error claro.

## Preguntas para practicar

1. ¿Por qué optimizar con PARSEC y no con las coordenadas?
2. ¿Por qué el primer exponente es 0,5?
3. ¿Qué cambia al usar dos radios en lugar de uno?
4. ¿Por qué un error pequeño en el borde de ataque puede importar en XFOIL?
5. ¿Cómo sabes que el error venía del método y no del optimizador?
6. ¿Por qué no basta con mirar el código de salida de XFOIL?
7. ¿Qué podría hacer mal un optimizador si los ángulos fallidos desaparecieran sin avisar?
8. Si tu optimizador reduce la resistencia un 2 %, ¿cómo demuestras que la mejora es real?
9. ¿Por qué se fija la sustentación y no el ángulo?
10. ¿Usarías este perfil en un avión real? ¿Qué comprobarías antes?
11. ¿Por qué el perfil de varios puntos mejora menos en 0,5 que el de un punto?
12. ¿Por qué un límite más estricto no debería dar un resultado mejor, y qué significa que ocurra?

## Un ejercicio

Crea el NACA 2412, aumenta `z_upper` un 10 % y compara `max_thickness()` antes y después. Intenta predecir el resultado antes de ejecutarlo.
