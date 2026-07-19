import torch

# ============================================
# 1. Forward pass: L = ((a*b) + c) * d
#    (mismo ejemplo de Karpathy, valores del video:
#     a=2, b=-3, c=10, d=-2)
# ============================================
a = torch.tensor(2.0,  requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)
d = torch.tensor(-2.0, requires_grad=True)

e = a * b        # e = -6
f = e + c        # f = 4
L = f * d        # L = -8

print(f"e = {e.item()}, f = {f.item()}, L = {L.item()}")

# ============================================
# 2. Inspeccionar el grafo: cada tensor intermedio
#    sabe qué operación lo creó (grad_fn)
# ============================================
print("\n--- Grafo computacional ---")
print(f"a.grad_fn = {a.grad_fn}")   # None: es hoja, nadie lo creó
print(f"e.grad_fn = {e.grad_fn}")   # MulBackward0
print(f"f.grad_fn = {f.grad_fn}")   # AddBackward0
print(f"L.grad_fn = {L.grad_fn}")   # MulBackward0

# next_functions = los predecesores (equivalente a _prev en micrograd)
print(f"\nL.grad_fn.next_functions = {L.grad_fn.next_functions}")
print(f"f.grad_fn.next_functions = {f.grad_fn.next_functions}")
# AccumulateGrad = nodo hoja donde se deposita el .grad

# ============================================
# 3. Backward pass
# ============================================
L.backward()

print("\n--- Gradientes (autograd) ---")
print(f"dL/da = {a.grad.item()}")
print(f"dL/db = {b.grad.item()}")
print(f"dL/dc = {c.grad.item()}")
print(f"dL/dd = {d.grad.item()}")

# ============================================
# 4. Verificación manual con regla de la cadena
#    L = f*d          -> dL/dd = f,  dL/df = d
#    f = e + c        -> dL/de = dL/df * 1 = d
#                        dL/dc = dL/df * 1 = d
#    e = a*b          -> dL/da = dL/de * b = d*b
#                        dL/db = dL/de * a = d*a
# ============================================
print("\n--- Verificación manual ---")
print(f"dL/da = d*b = {(d*b).item()}")   # -2 * -3 = 6
print(f"dL/db = d*a = {(d*a).item()}")   # -2 *  2 = -4
print(f"dL/dc = d   = {d.item()}")       # -2
print(f"dL/dd = f   = {f.item()}")       # 4

# ============================================
# 5. Bonus: acumulación de gradientes
#    L2 = a*a + a  -> dL2/da = 2a + 1 = 5
#    (a aparece en dos caminos: se SUMAN las contribuciones)
# ============================================
a2 = torch.tensor(2.0, requires_grad=True)
L2 = a2 * a2 + a2
L2.backward()
print(f"\ndL2/da (multi-camino) = {a2.grad.item()}")  # 2*2 + 1 = 5