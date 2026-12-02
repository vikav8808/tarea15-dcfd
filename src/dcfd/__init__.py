"""dcfd: CFD diferenciable con JAX (Tarea 15).

Se activa float64 al importar el paquete: la validacion del gradiente
(error relativo < 1e-6 frente a diferencias finitas) no es alcanzable en float32.
"""
import jax

jax.config.update("jax_enable_x64", True)
