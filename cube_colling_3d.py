#!/usr/bin/env python3
# cube_cooling_3d.py — FIXED for Dolfinx 0.10.0
import gmsh
import numpy as np
from mpi4py import MPI
from dolfinx import fem, io
from dolfinx.fem.petsc import LinearProblem
import ufl
import pyvista
from dolfinx.plot import vtk_mesh

# ------------------------------
# 1. Геометрия: куб 50×50×10 мм с закруглёнными углами R=1 мм (3D)
# ------------------------------
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
model = gmsh.model
model.add("cube")

Lx, Ly, Lz = 50.0, 50.0, 10.0
R = 1.0

# Создаём куб
cube = model.occ.addBox(0, 0, 0, Lx, Ly, Lz)
model.occ.synchronize()

# Находим ВСЕ угловые рёбра (где 2 координаты на границе)
edges = model.getEntities(1)
corner_edges = []
for dim, tag in edges:
    pts = model.getBoundary([(dim, tag)], False, False, True)
    if len(pts) == 2:
        # Получаем координаты точек
        p1_id, p2_id = abs(pts[0][1]), abs(pts[1][1])
        p1 = model.getValue(0, p1_id, [])
        p2 = model.getValue(0, p2_id, [])
        x1, y1, z1 = p1
        x2, y2, z2 = p2
        # Функция: точка на границе куба
        def on_boundary(x, y, z):
            return (abs(x) < 1e-6 or abs(x - Lx) < 1e-6) and \
                   (abs(y) < 1e-6 or abs(y - Ly) < 1e-6) or \
                   (abs(x) < 1e-6 or abs(x - Lx) < 1e-6) and \
                   (abs(z) < 1e-6 or abs(z - Lz) < 1e-6) or \
                   (abs(y) < 1e-6 or abs(y - Ly) < 1e-6) and \
                   (abs(z) < 1e-6 or abs(z - Lz) < 1e-6)
        if on_boundary(x1, y1, z1) and on_boundary(x2, y2, z2):
            corner_edges.append(tag)

print(f"Found {len(corner_edges)} corner edges for fillet.")

# Применяем филлет
if corner_edges:
    try:
        model.occ.fillet([cube], corner_edges, [R] * len(corner_edges))
        model.occ.synchronize()
        print("✅ Fillet applied.")
    except Exception as e:
        print("⚠️ Fillet failed, using sharp cube:", e)
else:
    print("⚠️ No corner edges found — using sharp cube.")

# Генерация сетки
model.mesh.setSize(model.getEntities(0), 2.0)
model.mesh.generate(3)
model.mesh.optimize("Netgen")

# Экспорт в Dolfinx — ЕДИНСТВЕННЫЙ вызов
from dolfinx.io import gmshio
domain, cell_tags, facet_tags = gmshio.model_to_mesh(model, MPI.COMM_WORLD, 0, gdim=3)
gmsh.finalize()  # ← один раз, после model_to_mesh

print(f"✅ 3D mesh generated: {domain.topology.index_map(3).size_local} cells")

# ------------------------------
# 2. Функциональные пространства
# ------------------------------
V = fem.VectorFunctionSpace(domain, ("Lagrange", 1))
W = fem.FunctionSpace(domain, ("DG", 0))

# ------------------------------
# 3–8. Расчёт — без изменений (работает в 0.10.0)
# ------------------------------
T_initial, T_final = 1220.0, 20.0
DeltaT = T_final - T_initial

nu, E_at_20 = 0.22, 33e9
lam = E_at_20 * nu / ((1 + nu) * (1 - 2 * nu))
mu = E_at_20 / (2 * (1 + nu))
alpha_avg = 6.0e-6
eps_qtz_vol = 0.008

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
eps = 0.5 * (ufl.nabla_grad(u) + ufl.nabla_grad(u).T)
I = ufl.Identity(3)
eps_total = (alpha_avg * DeltaT + eps_qtz_vol / 3.0) * I
sigma = lam * ufl.tr(eps - eps_total) * I + 2 * mu * (eps - eps_total)

a = ufl.inner(sigma, ufl.sym(ufl.nabla_grad(v))) * ufl.dx
L = fem.Constant(domain, 0.0) * ufl.dot(v, v) * ufl.dx

problem = LinearProblem(a, L, bcs=[], petsc_options={"ksp_type": "cg", "pc_type": "gamg"})
u_sol = problem.solve()

# Напряжения фон Мизеса
sigma_vm_expr = fem.Expression(
    ufl.sqrt(0.5 * (
        (sigma[0,0]-sigma[1,1])**2 + (sigma[1,1]-sigma[2,2])**2 + (sigma[2,2]-sigma[0,0])**2 +
        6*(sigma[0,1]**2 + sigma[1,2]**2 + sigma[0,2]**2)
    )),
    W.element.interpolation_points()
)
sigma_vm = fem.Function(W)
sigma_vm.interpolate(sigma_vm_expr)

sigma_max = np.max(sigma_vm.x.array) / 1e6
print(f"Max von Mises stress: {sigma_max:.2f} MPa")

# Экспорт
with io.XDMFFile(domain.comm, "cube_cooling_3d.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(u_sol, 0.0)
    xdmf.write_function(sigma_vm, 0.0)

print("Results saved to 'cube_cooling_3d.xdmf'")

# Превью (опционально)
try:
    topology, cell_types, geometry = vtk_mesh(domain, 3)
    grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)
    grid.point_data["sigma_vm"] = sigma_vm.x.array
    slice_z = grid.slice(normal=[0,0,1], origin=[Lx/2, Ly/2, Lz/2])
    plotter = pyvista.Plotter(off_screen=True)
    plotter.add_mesh(slice_z, scalars="sigma_vm", cmap="plasma")
    plotter.add_text(f"σ_max = {sigma_max:.1f} MPa", font_size=12)
    plotter.save_graphic("cube_cooling_preview.png")
    print("Preview saved.")
except Exception as e:
    print("Preview skipped:", e)

print("✅ Done.")