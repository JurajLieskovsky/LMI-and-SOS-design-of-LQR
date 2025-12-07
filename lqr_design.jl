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

## substituted Riccati equation inequality
@variable(model, S[1:4, 1:4])
@constraint(model, S >= 0, PSDCone())

M = [
    S*A'+A*S-B*inv(R)*B' S
    S -inv(Q)
]

@constraint(model, M <= 0, PSDCone())

## reverse constraint
@variable(model, P[1:4, 1:4])
@constraint(model, P >= 0, PSDCone())

N = [
    P I(4)
    I(4) S
]

@constraint(model, N >= 0, PSDCone())

@objective(model, Min, tr(P))

optimize!(model)

## solution
display(termination_status(model))

display(inv(value(S)))
display(value(P))

# Check if solutions is equal to specialized solver
arec_S, _ = MatrixEquations.arec(A, B, R, Q)
display(arec_S) 
