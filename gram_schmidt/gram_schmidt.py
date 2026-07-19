"""
Nivel 1 — versión directa con loops. Recibe una matriz A de forma (n, k) cuyas columnas
son los vectores a ortogonalizar, y devuelve Q con columnas ortonormales.
Usa torch.dot(), torch.norm(), e indexado de columnas A[:, i].
Es la traducción literal del algoritmo que conoces de Apostol.

Nivel 2 — vectorizar la proyección interna. En lugar de restar las proyecciones una por una
con un loop interno, calcula todas las proyecciones contra los vectores ya ortogonalizados
de una sola vez con un producto matricial: si Q_parcial tiene forma (n, i), entonces Q_parcial @ (Q_parcial.T @ v)
te da la proyección de v sobre el subespacio generado, en una sola expresión.
Ahí practicas @, transpuestas y pensar en formas.

Nivel 3 — verificación. Comprueba que Q.T @ Q es (casi) la identidad
con torch.allclose(Q.T @ Q, torch.eye(k), atol=1e-6), y compara contra la implementación
nativa torch.linalg.qr(A). Ojo: los signos de las columnas pueden diferir y ambas
respuestas son válidas.
"""

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = "cpu"

def gram_schmidt_v1(*, A: torch.Tensor, atol: float = 1e-8) -> torch.Tensor:
    """Ortonormaliza las filas de A (Gram-Schmidt clásico, versión con loops)."""
    r = []
    for i, x in enumerate(A):
        y = x.clone()
        for old in r:
            # old ya es unitario => dot(old, old) = 1, no hace falta el denominador
            y -= torch.dot(x, old) * old

        norm_y = torch.norm(y)
        if norm_y < atol:
            raise ValueError(
                f"La fila {i} es (casi) linealmente dependiente de las anteriores"
            )
        r.append(y / norm_y)  # normalizar ANTES de guardar

    return torch.stack(r)


def gram_schmidt_v2(*, A: torch.Tensor, atol: float = 1e-8) -> torch.Tensor:
    """Ortonormaliza las filas de A (Gram-Schmidt clásico, proyección vectorizada)."""
    n_vecs = A.shape[0]
    Q = torch.empty_like(A)
    for i in range(n_vecs):
        x = A[i]
        if i > 0:
            Q_prev = Q[:i]  # vista (i, n): filas ya ortonormales
            proj = Q_prev.T @ (
                Q_prev @ x
            )  # proyección sobre el subespacio, de un golpe
            y = x - proj
        else:
            y = x.clone()

        norm_y = torch.norm(y)
        if norm_y < atol:
            raise ValueError(
                f"La fila {i} es (casi) linealmente dependiente de las anteriores"
            )
        Q[i] = y / norm_y
    return Q


def verify_orthonormal(*, Q: torch.Tensor, atol: float = 1e-5) -> bool:
    """Verifica que las filas de Q sean ortonormales: Q @ Q.T == I."""
    k = Q.shape[0]
    identity = torch.eye(k, device=Q.device, dtype=Q.dtype)
    return torch.allclose(Q @ Q.T, identity, atol=atol)


def gram_schmidt_v3(*, A: torch.Tensor) -> torch.Tensor:
    """Ortonormaliza las filas de A usando la QR nativa (Householder)."""
    # torch.linalg.qr trabaja con la convención de COLUMNAS:
    # descompone A = Q R donde las columnas de Q son ortonormales.
    # Como nuestros vectores son filas, transponemos a la entrada y a la salida.
    Q_cols, R = torch.linalg.qr(A.T)  # A.T: (n, k) con vectores como columnas
    return Q_cols.T  # de vuelta a filas: (k, n)


if __name__ == "__main__":
    import time

    def benchmark(fn, *, A, reps=5):
        fn(A=A)  # warmup: paga inicialización CUDA / compilación de kernels
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(A=A)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return sorted(times)[len(times) // 2]  # mediana

    A_big = torch.randn(5000, 5000, device=device)

    t1 = benchmark(gram_schmidt_v1, A=A_big)
    t2 = benchmark(gram_schmidt_v2, A=A_big)
    t3 = benchmark(gram_schmidt_v3, A=A_big)

    print(f"v1 (loops):        {t1:.4f}s")
    print(f"v2 (vectorizada):  {t2:.4f}s   ({t1/t2:.1f}x vs v1)")
    print(f"v3 (linalg.qr):    {t3:.4f}s   ({t1/t3:.1f}x vs v1, {t2/t3:.1f}x vs v2)")

    # Sanidad: las tres deben producir filas ortonormales
    Q3 = gram_schmidt_v3(A=A_big)
    print("¿v3 ortonormal?", verify_orthonormal(Q=Q3))
