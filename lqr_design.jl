using JuMP
using LinearAlgebra
using MatrixEquations
using ForwardDiff
using Mosek, MosekTools

using UCNCartPoleODE

# cart-pole model
cartpole = UCNCartPoleODE.Model(9.81, 1, 0.1, 0.2)
dynamics(x, u) = UCNCartPoleODE.f(cartpole, x, u)

# equilibrium
x_eq = [0.0, 0, 1, 0, 0]
u_eq = [0.0]

# system linearization
E = UCNCartPoleODE.jacobian(x_eq)
A = E' * ForwardDiff.jacobian(x -> dynamics(x, u_eq), x_eq) * E
B = E' * ForwardDiff.jacobian(u -> dynamics(x_eq, u), u_eq)

# LQR weights
Q = diagm([1e1, 1e2, 1, 1])
R = Matrix{Float64}(I, 1, 1)

# LMI LQR design
model = Model(Mosek.Optimizer)

@variable(model, P[1:4, 1:4])
@constraint(model, P >= 0, PSDCone())

M = [
    A'*P+P*A+Q P*B
    B'*P R
]

@constraint(model, M >= 0, PSDCone())

@objective(model, Max, tr(P))

optimize!(model)

## solution
display(termination_status(model))
display(value(P))

# Check that it is indeed stabilizing
S = inv(value(P))

γ = 0 # esssentially the smallest permitted eigenvalue of P

N = S * A' + A * S - 2 * B * inv(R) * B' + γ * S * S

λ, V = eigen(N)

@assert(all(λ .<= 0))

# Check if solutions is equal to specialized solver
arec_P, _ = MatrixEquations.arec(A, B, R, Q)

@assert isapprox(arec_P, value(P), rtol=1e-6)
