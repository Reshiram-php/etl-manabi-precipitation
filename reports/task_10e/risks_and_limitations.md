# Task 10E - Riesgos y limitaciones

- Veredicto de ejecucion: BLOCKED hasta aprobar limites exactos de bloques y politica de buffer.
- No existe un artefacto previo de asignacion espacial aprobada. El candidato usa bandas latitudinales contiguas y minimax sobre 157 celdas elegibles; requiere aprobacion y no debe guardarse como artefacto de entrenamiento hasta decidir D1.
- Los conteos geometricos de la documentacion (39-40 para 4 bloques, 31-32 para 5) no se reproducen con las 157 celdas elegibles actuales. Con 4 bloques el mejor candidato es 44/38/39/36; con 5, 34/30/27/30/36.
- La tabla documental de celdas de entrenamiento tras buffer de 3 celdas (63-89 para 4 bloques) tampoco coincide exactamente: el candidato produce 84/63/71/91; B4 queda una celda por encima del maximo documentado. Con 5 bloques, 93/78/72/80/91 si cae en 64-95.
- El buffer aprobado de 3 celdas no elimina el solapamiento directo: los parches 7x7 se solapan si la distancia Chebyshev entre centros es <=6. Se necesita un buffer de 6 celdas para separacion directa >=7; por tanto, la asercion documental de que ninguna celda de entrenamiento queda a <=3 celdas del holdout no se cumple con el buffer de 3.
- Un buffer de 6 celdas reduce mucho el entrenamiento en folds interiores: quedan 26 celdas en los bloques 2 y 3 del esquema de 4; aun asi hay >9,000 positivos de entrenamiento por fold.
- La autocorrelacion espacial y la dependencia meteorologica no desaparecen con ningun buffer geometrico. Las metricas deben reportarse por bloque, no como muestras independientes.
- El leakage temporal se mantiene controlado solo si se respetan las particiones y purgas aprobadas. El protocolo B entrena con anos de validacion/prueba de otros bloques y no se recomienda.
- Los escaladores globales de Task 10D incluyen todos los bloques. Para una evaluacion espacial estricta hay que reajustar escaladores por fold usando solo celdas/fechas de entrenamiento fuera del bloque retenido y su buffer.
- Task 10D no entreno modelos. Task 10E tampoco entrena, no descarga, no crea datasets y no modifica artefactos previos.
