using Pkg

println("Julia version:  ", VERSION)
println("Active project: ", Base.active_project())
println("Host:           ", gethostname())

using CUDA
using ITensors
using ITensorMPS
using NDTensors
using Adapt
using JLD2

println("CUDA functional: ", CUDA.functional())
println("CUDA device:     ", CUDA.device())

Pkg.status()
println("Environment check passed.")
