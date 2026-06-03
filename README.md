# Post-Contenido 1 CUDA Benchmark CPU vs GPU
Arquitectura de Computadores - Unidad 11
# Post-Contenido 1 CUDA Benchmark CPU vs GPU
**Arquitectura de Computadores - Unidad 11**
**Estudiante:** William Camilo Lgor Cely Urbina

## Descripción del Entorno
* **OS:** Ubuntu 20.04 LTS (o Google Colab si aplicaste la alternativa)
* **GPU:** Tesla T4 (o el modelo de nvidia-smi)
* **CUDA Version:** 12.x

## Resultados VectorAdd
| Elementos (N) | CPU (ms) | GPU Kernel (ms) | GPU Total c/ Memcpy (ms) |
| :--- | :--- | :--- | :--- |
| 1M | XX.XX | XX.XX | XX.XX |
| 4M | XX.XX | XX.XX | XX.XX |
| 16M | XX.XX | XX.XX | XX.XX |

## Resultados MatMul ($C = A \times B$)
| Tamaño (N) | Naïve Kernel (ms) | Tiled Kernel (ms) | Speedup (Naïve / Tiled) |
| :--- | :--- | :--- | :--- |
| 512 | XX.XX | XX.XX | XX.XX x |
| 1024 | XX.XX | XX.XX | XX.XX x |

## Análisis
Para operaciones con valores de N pequeños, la CPU puede llegar a mostrar tiempos totales mejores que la GPU debido al "cuello de botella" que representa el bus PCI-Express. Transferir los datos desde la memoria RAM del Host hacia la memoria del Device (cudaMemcpy) toma un tiempo fijo inicial que eclipsa el tiempo de procesamiento. Sin embargo, para N grandes (16M), el paralelismo masivo de los miles de núcleos CUDA compensa con creces esta latencia de transferencia, mostrando un rendimiento inmensamente superior.

Por otro lado, en la multiplicación de matrices, la técnica de *Tiling* usando memoria compartida (Shared Memory) demuestra una reducción drástica del tiempo de ejecución. Esto ocurre porque la memoria compartida está ubicada directamente dentro de los Streaming Multiprocessors (SM) de la GPU, comportándose como una caché L1 gestionada por el usuario, evitando que cada hilo tenga que ir a la lenta memoria global para solicitar el mismo elemento repetidas veces.
