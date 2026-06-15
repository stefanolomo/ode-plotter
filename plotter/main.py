import matplotlib
matplotlib.use('Qt5Agg')
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. Pedir coeficientes por consola
# Sistema: x' = a*x + b*y
#          y' = c*x + d*y
print("Ingresá los coeficientes del sistema lineal 2D:")
print("  x' = a·x + b·y")
print("  y' = c·x + d·y")
a = float(input("a = "))
b = float(input("b = "))
c = float(input("c = "))
d = float(input("d = "))

print(f"\nSistema: x' = {a}·x + ({b})·y")
print(f"         y' = {c}·x + ({d})·y\n")

def sistema_lineal(t, z):
    x, y = z
    dxdt = a * x + b * y
    dydt = c * x + d * y
    return [dxdt, dydt]

# 2. Configurar la simulación
print("\nIngresá el intervalo de tiempo:")
t0 = float(input("t inicio = "))
tf = float(input("t fin    = "))
t_span = (t0, tf)
t_eval = np.linspace(t0, tf, 1000)

print("\nIngresá las condiciones iniciales:")
x0 = float(input("x(0) = "))
y0 = float(input("y(0) = "))
condiciones_iniciales = [x0, y0]

# 3. Resolver numéricamente
sol = solve_ivp(sistema_lineal, t_span, condiciones_iniciales, t_eval=t_eval)

# 4. Graficar
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Gráfico 1: Evolución temporal
ax1.plot(sol.t, sol.y[0], label='x(t)', color='royalblue')
ax1.plot(sol.t, sol.y[1], label='y(t)', color='darkorange')
ax1.set_xlabel('Tiempo (t)')
ax1.set_ylabel('Variables')
ax1.set_title('Evolución Temporal')
ax1.legend()
ax1.grid(True)

# Gráfico 2: Retrato de fase con campo de vectores
x_vals = np.linspace(-3, 3, 20)
y_vals = np.linspace(-3, 3, 20)
X, Y = np.meshgrid(x_vals, y_vals)
DX, DY = a * X + b * Y, c * X + d * Y  # Las mismas ecuaciones del sistema

ax2.streamplot(X, Y, DX, DY, color='gray', density=1, linewidth=1, arrowsize=1)
ax2.plot(sol.y[0], sol.y[1], color='red', linewidth=2, label='Trayectoria')
ax2.scatter(condiciones_iniciales[0], condiciones_iniciales[1], color='red', zorder=5)
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_title('Retrato de Fase')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('ode_plot.png', dpi=150)
print("Gráfico guardado en ode_plot.png")
try:
    plt.show()
except KeyboardInterrupt:
    pass
