using JuMP
using LinearAlgebra
using MatrixEquations
using ForwardDiff
# using Mosek, MosekTools
using Clarabel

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

invQ = inv(Q)
# LMI LQR design
model = Model(Clarabel.Optimizer)

## modified cost
@variable(model, invq̃[1:4])
invQ̃ = diagm(invq̃) # could be V^T λ V if V were eigenvectors of Q

@constraint(model, invQ̃ >= invQ, PSDCone())

## substituted Riccati equation inequality
@variable(model, S[1:4, 1:4])
@constraint(model, S >= 0, PSDCone())

M = [
    S*A'+A*S-B*inv(R)*B' S
    S -invQ̃
]

@constraint(model, M <= 0, PSDCone())

## Additional lyapunov guarantee
γ = 1e-3

L = [
    S*A'+A*S-2*B*inv(R)*B' S
    S -1/γ*I
]

@constraint(model, L <= 0, PSDCone())

## inverse equality constraint
@variable(model, P[1:4, 1:4])
@constraint(model, P >= 0, PSDCone())

N = [
    P I(4)
    I(4) S
]

@constraint(model, N >= 0, PSDCone())

## arbitrary relaxation to decrease aggresiveness
@constraint(model, P <= 150 * I(4), PSDCone()) # if we go lower, we start running into numerical issues
# this should actually be something to do with dV/dt instead of V itself
# (in the SOS case it would be best applied for input constraints)

## Modified objective
# if this parameter is sufficiently small, we get a good match between P and S^{-1}
# the smaller it is the more it modifies the the problem original problem
ρ = 1e4
# I think it is quite possible that the missmatch could be solved using some form of ADMM

@objective(model, Min, tr(P) + ρ * tr(invQ̃ - invQ))

## optimization
optimize!(model)

## solution
display(termination_status(model))

display(inv(value(invQ̃)))
display(inv(value(S)))
display(value(P))

# Check if solutions is equal to specialized solver
arec_S, _ = MatrixEquations.arec(A, B, R, Q)
display(arec_S)

## extra
eigen(value(P))
eigen(inv(value(S)))
