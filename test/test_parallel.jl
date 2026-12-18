using Test
using ParallelStencil
import ParallelStencil: @reset_parallel_stencil, @is_initialized, SUPPORTED_PACKAGES, PKG_CUDA, PKG_AMDGPU, PKG_METAL, PKG_THREADS, PKG_POLYESTER, PKG_KERNELABSTRACTIONS, @select_hardware, @current_hardware, INDICES, INDICES_INN, INDICES_DIR, ARRAYTYPES, FIELDTYPES, SCALARTYPES
import ParallelStencil: @require, @prettystring, @gorgeousstring, @isgpu, @iscpu, interpolate, @metadata
import ParallelStencil: checkargs_parallel, validate_body, parallel, parallel_indices
using ParallelStencil.Exceptions
import ParallelStencil.FiniteDifferences2D
using ParallelStencil.FiniteDifferences3D
using ParallelStencil.FieldAllocators
import ParallelStencil.FieldAllocators: @XXYYZField, @XYYZZField
import ParallelStencil.ParallelKernel: handle, @ka, prettystring
ix, iy, iz = INDICES[1], INDICES[2], INDICES[3]
ixi, iyi, izi = INDICES_INN[1], INDICES_INN[2], INDICES_INN[3]
ixd, iyd, izd = INDICES_DIR[1], INDICES_DIR[2], INDICES_DIR[3]
ix_s, iy_s, iz_s = "var\"$ix\"", "var\"$iy\"", "var\"$iz\""
include(joinpath(@__DIR__, "packages.jl")) # Selection of the packages to test (TEST_PACKAGES), imports of the backend packages.

parallel_indices(args::Union{Symbol,Expr}...; package::Symbol=ParallelStencil.ParallelKernel.get_package(@__MODULE__)) = (ParallelStencil.checkargs_parallel_indices(args...); ParallelStencil.parallel_indices(LineNumberNode(@__LINE__, Symbol(@__FILE__)), @__MODULE__, args...; package=package))


@testset "$(basename(@__FILE__))" verbose=true begin # NOTE: the package testsets are nested in this testset (and the package loop is run at run time) in order to test all packages even if the tests of one package fail.
for package in TEST_PACKAGES
    FloatDefault = (package == PKG_METAL) ? Float32 : Float64 # Metal does not support Float64

eval(:(
    @testset "$(basename(@__FILE__)) (package: $(nameof($package)))" begin
        @testset "1. parallel macros" begin
            @require !@is_initialized()
            @init_parallel_stencil($package, $FloatDefault, 3, nonconst_metadata=true)
            @require @is_initialized()
            @static if $package == $PKG_KERNELABSTRACTIONS
                @select_hardware(:cpu)
            end
            @testset "@parallel <kernelcall>" begin # NOTE: calls must go to ParallelStencil.ParallelKernel.parallel and must therefore give the same result as in ParallelKernel, except for memopt tests (tests copied 1-to-1 from there).
                @static if $package == $PKG_CUDA
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 function f_memopt!(A2, A)
                        if (1 < iz < size(A2, 3))
                            A2[ix, iy, iz] = A[ix, iy, iz + 1] - 2 * A[ix, iy, iz] + A[ix, iy, iz - 1]
                        end
                        return
                    end
                    @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 loopsize=3 function f_memopt_2d!(A2, A)
                        if (1 < iy < size(A2, 2))
                            A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                        end
                        return
                    end
                    call = @prettystring(1, @parallel f(A))
                    @test occursin("CUDA.@cuda", call)
                    @test occursin("ParallelStencil.compute_parallel_ranges(Val", call)
                    @test occursin("nb_parallel_indices", call)
                    @test occursin("CUDA.synchronize(CUDA.stream(); blocking = true)", call)
                    call = @prettystring(1, @parallel ranges f(A))
                    @test occursin("CUDA.@cuda blocks = ParallelStencil.ParallelKernel.compute_nblocks(length.(ParallelStencil.ParallelKernel.promote_ranges(ranges)), ParallelStencil.ParallelKernel.compute_nthreads(length.(ParallelStencil.ParallelKernel.promote_ranges(ranges)); nthreads_x_max = 32)) threads = ParallelStencil.ParallelKernel.compute_nthreads(length.(ParallelStencil.ParallelKernel.promote_ranges(ranges)); nthreads_x_max = 32) stream = CUDA.stream() f(A, ParallelStencil.ParallelKernel.promote_ranges(ranges), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[3])))", call)
                    call = @prettystring(1, @parallel nblocks nthreads f(A))
                    @test occursin("CUDA.@cuda blocks = nblocks threads = nthreads stream = CUDA.stream() f(A, ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[3])))", call)
                    call = @prettystring(1, @parallel ranges nblocks nthreads f(A))
                    @test occursin("CUDA.@cuda blocks = nblocks threads = nthreads stream = CUDA.stream() f(A, ParallelStencil.ParallelKernel.promote_ranges(ranges), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[3])))", call)
                    call = @prettystring(1, @parallel nblocks nthreads stream=mystream f(A))
                    @test occursin("CUDA.@cuda blocks = nblocks threads = nthreads stream = mystream f(A, ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[3])))", call)
                    call = @prettystring(2, @parallel f_memopt!(A2, A))
                    @test occursin("CUDA.@cuda", call)
                    @test occursin(".memopt", call)
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                    call = @prettystring(2, @parallel ranges f_memopt!(A2, A))
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("CUDA.@cuda blocks = var\"##nblocks", call)
                    @test occursin("f_memopt!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(ranges)", call)
                    call = @prettystring(2, @parallel f_memopt_2d!(A2, A))
                    @test occursin("CUDA.@cuda", call)
                    @test occursin(".memopt", call)
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt_2d!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                elseif $package == $PKG_AMDGPU
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 function f_memopt!(A2, A)
                        if (1 < iz < size(A2, 3))
                            A2[ix, iy, iz] = A[ix, iy, iz + 1] - 2 * A[ix, iy, iz] + A[ix, iy, iz - 1]
                        end
                        return
                    end
                    @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 loopsize=3 function f_memopt_2d!(A2, A)
                        if (1 < iy < size(A2, 2))
                            A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                        end
                        return
                    end
                    call = @prettystring(1, @parallel f(A))
                    @test occursin("AMDGPU.@roc", call)
                    @test occursin("ParallelStencil.compute_parallel_ranges(Val", call)
                    @test occursin("nb_parallel_indices", call)
                    @test occursin("AMDGPU.synchronize(AMDGPU.stream(); blocking = true)", call)
                    call = @prettystring(1, @parallel ranges f(A))
                    @test occursin("AMDGPU.@roc gridsize = ParallelStencil.ParallelKernel.compute_nblocks(length.(ParallelStencil.ParallelKernel.promote_ranges(ranges)), ParallelStencil.ParallelKernel.compute_nthreads(length.(ParallelStencil.ParallelKernel.promote_ranges(ranges)); nthreads_x_max = 64)) groupsize = ParallelStencil.ParallelKernel.compute_nthreads(length.(ParallelStencil.ParallelKernel.promote_ranges(ranges)); nthreads_x_max = 64) stream = AMDGPU.stream() f(A, ParallelStencil.ParallelKernel.promote_ranges(ranges), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[3])))", call)
                    call = @prettystring(1, @parallel nblocks nthreads f(A))
                    @test occursin("AMDGPU.@roc gridsize = nblocks groupsize = nthreads stream = AMDGPU.stream() f(A, ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[3])))", call)
                    call = @prettystring(1, @parallel ranges nblocks nthreads f(A))
                    @test occursin("AMDGPU.@roc gridsize = nblocks groupsize = nthreads stream = AMDGPU.stream() f(A, ParallelStencil.ParallelKernel.promote_ranges(ranges), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ranges))[3])))", call)
                    call = @prettystring(1, @parallel nblocks nthreads stream=mystream f(A))
                    @test occursin("AMDGPU.@roc gridsize = nblocks groupsize = nthreads stream = mystream f(A, ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[1])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[2])), (Int64)(length((ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads)))[3])))", call)
                    call = @prettystring(2, @parallel f_memopt!(A2, A))
                    @test occursin("AMDGPU.@roc", call)
                    @test occursin(".memopt", call)
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                    call = @prettystring(2, @parallel ranges f_memopt!(A2, A))
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("AMDGPU.@roc gridsize = var\"##nblocks", call)
                    @test occursin("f_memopt!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(ranges)", call)
                    call = @prettystring(2, @parallel f_memopt_2d!(A2, A))
                    @test occursin("AMDGPU.@roc", call)
                    @test occursin(".memopt", call)
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt_2d!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                elseif $package == $PKG_KERNELABSTRACTIONS
                    call = @prettystring(1, @parallel f(A))
                    @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                    @test occursin("handle(ParallelStencil.ParallelKernel.current_hardware(@__MODULE__()), :$PKG_KERNELABSTRACTIONS)", call)
                    @test occursin("compute_nblocks", call)
                    @test occursin("compute_nthreads", call)
                    @test occursin("ParallelStencil.compute_parallel_ranges(Val", call)
                    @test occursin("nb_parallel_indices", call)
                    @test !occursin("CUDA.@cuda", call)
                    @test !occursin("AMDGPU.@roc", call)
                    call = @prettystring(1, @parallel ranges f(A))
                    @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                    @test occursin("handle(ParallelStencil.ParallelKernel.current_hardware(@__MODULE__()), :$PKG_KERNELABSTRACTIONS)", call)
                    call = @prettystring(1, @parallel nblocks nthreads f(A))
                    @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                    @test occursin("handle(ParallelStencil.ParallelKernel.current_hardware(@__MODULE__()), :$PKG_KERNELABSTRACTIONS)", call)
                    call = @prettystring(1, @parallel ranges nblocks nthreads f(A))
                    @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                    @test occursin("handle(ParallelStencil.ParallelKernel.current_hardware(@__MODULE__()), :$PKG_KERNELABSTRACTIONS)", call)
                    call = @prettystring(1, @parallel nblocks nthreads stream=mystream f(A))
                    @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                    @test occursin("queue = mystream", call)
                    # call = @prettystring(2, @parallel memopt=true f(A))
                    # @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                    # call = @prettystring(2, @parallel ranges memopt=true f(A))
                    # @test occursin("ParallelStencil.ParallelKernel.@ka", call)
                elseif @iscpu($package)
                    call = @prettystring(1, @parallel f(A))
                    @test occursin("f(A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                    @test occursin("ParallelStencil.compute_parallel_ranges(Val", call)
                    @test occursin("nb_parallel_indices", call)
                    call = @prettystring(1, @parallel ranges f(A))
                    @test occursin(".memopt", call)
                    @test occursin("f(A, ParallelStencil.ParallelKernel.promote_ranges(ranges)", call)
                    call = @prettystring(1, @parallel nblocks nthreads f(A))
                    @test occursin(".memopt", call)
                    @test occursin("f(A, ParallelStencil.ParallelKernel.promote_ranges(ParallelStencil.ParallelKernel.compute_ranges(nblocks .* nthreads))", call)
                    call = @prettystring(1, @parallel ranges nblocks nthreads f(A))
                    @test occursin(".memopt", call)
                    @test occursin("f(A, ParallelStencil.ParallelKernel.promote_ranges(ranges)", call)
                    call = @prettystring(1, @parallel stream=mystream f(A))
                    @test occursin("f(A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                    @test occursin("ParallelStencil.compute_parallel_ranges(Val", call)
                    @test occursin("nb_parallel_indices", call)
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 function f_memopt!(A2, A)
                        if (1 < iz < size(A2, 3))
                            A2[ix, iy, iz] = A[ix, iy, iz + 1] - 2 * A[ix, iy, iz] + A[ix, iy, iz - 1]
                        end
                        return
                    end
                    @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 loopsize=3 function f_memopt_2d!(A2, A)
                        if (1 < iy < size(A2, 2))
                            A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                        end
                        return
                    end
                    call = @prettystring(2, @parallel f_memopt!(A2, A))
                    @test occursin(".memopt", call)
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                    call = @prettystring(2, @parallel ranges f_memopt!(A2, A))
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(ranges)", call)
                    call = @prettystring(2, @parallel f_memopt_2d!(A2, A))
                    @test occursin(".memopt", call)
                    @test occursin("ParallelStencil.compute_memopt_nthreads_nblocks(Val", call)
                    @test occursin("ParallelStencil.compute_memopt_shmem(Val", call)
                    @test occursin("f_memopt_2d!(A2, A, ParallelStencil.ParallelKernel.promote_ranges(", call)
                end;
            end;
            @static if $package != $PKG_KERNELABSTRACTIONS
                @testset "memopt with named-tuple component optvars/optranges" begin
                    # Regression test for dotted field identifiers (`V.z`, `BV.z`) in `optvars`/`optranges`.
                    # The explicit dotted identifiers select a single component of a `@VectorField`/
                    # `@BVectorField` for memory optimization. The output field is sized to match the
                    # respective finite-difference result (`@d_za(V.z)` -> `(nx-2,ny-2,nz-2)`;
                    # `@d_zi(BV.z)` -> `(nx-2,ny-2,nz)`), so `@all(A2)` writes the whole output.
                    # The macro-expansion shape is verified on every backend; the runtime result is
                    # verified against a CPU array-programming reference on the GPU backends, where
                    # the memory optimization preserves numerical results (the default padding=false
                    # code path is exercised here).
                    nxyz   = (8, 8, 8)
                    @parallel memopt=true loopsize=3 optvars=V.z optranges=(V.z=(0:1,0:1,-1:1),) function fd_memopt_vector_z!(A2, V)
                        @all(A2) = @d_za(V.z)
                        return
                    end
                    call = @prettystring(2, @parallel fd_memopt_vector_z!(A2, V))
                    @test occursin(".memopt", call)
                    @test occursin("fd_memopt_vector_z!", call)
                    @parallel memopt=true loopsize=3 optvars=BV.z optranges=(BV.z=(0:1,0:1,-1:1),) function fd_memopt_bvector_z!(A2, BV)
                        @all(A2) = @d_zi(BV.z)
                        return
                    end
                    call = @prettystring(2, @parallel fd_memopt_bvector_z!(A2, BV))
                    @test occursin(".memopt", call)
                    @test occursin("fd_memopt_bvector_z!", call)
                    @static if $package in ($PKG_CUDA, $PKG_AMDGPU)
                        # `V.z` (`@VectorField` z-component) has size `(nx-2,ny-2,nz-1)`, so
                        # `@d_za(V.z)` has size `(nx-2,ny-2,nz-2)`; `BV.z` (`@BVectorField`
                        # z-component) has size `(nx,ny,nz+1)`, so `@d_zi(BV.z) = @inn_xy(@d_za(BV.z))`
                        # has size `(nx-2,ny-2,nz)`. Quadratic synthetic data makes the first
                        # z-difference vary across the domain (a non-trivial check).
                        A2     = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]-2))
                        A2_ref = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]-2))
                        V      = @VectorField(nxyz)
                        copy!(V.z, [(ix + (iy-1)*size(V.z,1) + (iz-1)*size(V.z,1)*size(V.z,2))^2 for ix=1:size(V.z,1), iy=1:size(V.z,2), iz=1:size(V.z,3)])
                        @parallel memopt=true fd_memopt_vector_z!(A2, V)
                        A2_ref .= V.z[:, :, 2:end] .- V.z[:, :, 1:end-1]
                        @test all(Array(A2) .== Array(A2_ref))
                        A2     = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]))
                        A2_ref = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]))
                        BV     = @BVectorField(nxyz)
                        copy!(BV.z, [(ix + (iy-1)*size(BV.z,1) + (iz-1)*size(BV.z,1)*size(BV.z,2))^2 for ix=1:size(BV.z,1), iy=1:size(BV.z,2), iz=1:size(BV.z,3)])
                        @parallel memopt=true fd_memopt_bvector_z!(A2, BV)
                        A2_ref .= BV.z[2:end-1, 2:end-1, 2:end] .- BV.z[2:end-1, 2:end-1, 1:end-1]
                        @test all(Array(A2) .== Array(A2_ref))
                    end
                end;
            end
            @testset "KernelAbstractions runtime reselection" begin
                @static if $package == $PKG_KERNELABSTRACTIONS
                    @require KernelAbstractions.functional(KernelAbstractions.CPU())
                    N = 8
                    @parallel_indices (ix) function ka_double!(A)
                        A[ix] = A[ix] + one(eltype(A))
                        return
                    end
                    valid_symbols = (:cpu, KA_GPU_SYMBOLS...)
                    last_symbol = :hw_none
                    try
                        for symbol in (:cpu, KA_GPU_SYMBOLS...)
                            if symbol == :gpu_cuda && !(PKG_CUDA in TEST_PACKAGES)
                                @test_skip "KernelAbstractions GPU symbol :gpu_cuda unavailable"
                                continue
                            elseif symbol == :gpu_amd && !(PKG_AMDGPU in TEST_PACKAGES)
                                @test_skip "KernelAbstractions GPU symbol :gpu_amd unavailable"
                                continue
                            elseif symbol == :gpu_metal && !(PKG_METAL in TEST_PACKAGES)
                                @test_skip "KernelAbstractions GPU symbol :gpu_metal unavailable"
                                continue
                            elseif symbol == :gpu_oneapi && !(isdefined(ParallelStencil.ParallelKernel, :PKG_ONEAPI) && ParallelStencil.ParallelKernel.PKG_ONEAPI in TEST_PACKAGES)
                                @test_skip "KernelAbstractions GPU symbol :gpu_oneapi unavailable"
                                continue
                            end
                            @select_hardware(symbol)
                            FloatHardware = (symbol == :gpu_metal) ? Float32 : Float64 # Metal does not support Float64
                            A = @zeros(N, eltype=FloatHardware)
                            @parallel (1:N) ka_double!(A)
                            @test all(Array(A) .== one(eltype(A)))
                            last_symbol = symbol
                        end
                        @test @current_hardware() in valid_symbols
                        @test @current_hardware() == last_symbol
                    finally
                        @select_hardware(:cpu) # NOTE: restore the default hardware also if a test errors, as the hardware selection persists for all remaining tests of this file.
                    end
                    @test @current_hardware() == :cpu
                end
            end
            @testset "double_buffering_opt" begin
                @testset "no-op when no 2B fields" begin
                    s = @prettystring(1, @parallel f(A, B) = (@all(A) = @all(B) + 1.0; return))
                    @test !occursin("double_buffering_opt", s)
                    @test !occursin("onthefly", s)
                end;
                @testset "rewrite with @all-updated 2B field" begin
                    s = @prettystring(1, @parallel function step_db!(Pt::Field2B, A::Data.Number)
                        @all(Pt) = @all(A) + 1.0
                        return
                    end)
                    @test occursin("double_buffering_opt", s)
                    @test occursin("onthefly", s)
                    @test occursin("Pt.out", s)
                    s2 = @prettystring(2, @parallel function step_db2!(Pt::Field2B, A::Data.Number)
                        @all(Pt) = @all(A) + 1.0
                        return
                    end)
                    @test occursin("function step_db2!(::ParallelStencil.KernelMetadata, Pt::Field2B, A::Data.Number", s2)
                    @test occursin(r"Pt\.out\[[^\]]*\] = A\[", s2) # NOTE: the on-the-fly variable of Pt is expanded (inlined) by ParallelStencil.
                end;
                @testset "rewrite with partial-update 2B field" begin
                    s = @prettystring(1, @parallel function step_db_part!(V::XField2B, A::Field)
                        @inn(V) = @inn(V) + @all(A)
                        return
                    end)
                    @test occursin("V.out", s)
                    @test occursin("V.in", s)
                    @test !occursin("onthefly", s)
                end;
                @testset "rewrite with both @all and partial-update 2B fields" begin
                    s = @prettystring(1, @parallel function step_stokes!(Pt::Field2B, V::BVectorField2B, Mus::Field)
                        @all(Pt) = @all(Mus)
                        @inn(V.x) = @inn(V.x) + @all(Pt)
                        return
                    end)
                    @test occursin("V.in.x", s)
                    @test occursin("onthefly", s)
                    @test occursin("Pt.out", s)
                    @test occursin("V.out.x", s)
                end;
                @testset "double_buffering_opt=false skips rewrite" begin
                    s = @prettystring(1, @parallel double_buffering_opt=false function step_db_skip!(Pt::Field2B, A::Data.Number)
                        @all(Pt) = @all(A) + 1.0
                        return
                    end)
                    @test !occursin("onthefly", s)
                    @test !occursin("Pt.in", s)
                    @test !occursin("Pt.out", s)
                end;
                @testset "multiple @all(A) error" begin
                    @test_throws ArgumentError parallel(LineNumberNode(@__LINE__, Symbol(@__FILE__)), @__MODULE__, :(ndims=3),
                    :(function step_db_err!(Pt::Field2B, A::Data.Number)
                        @all(Pt) = @all(A) + 1.0
                        @all(Pt) = @all(Pt) * 2.0
                        return
                    end))
                end;
                @testset "@parallel_indices: 2B fields usable, no rewrite" begin
                    s = @prettystring(1, @parallel_indices (ix, iy, iz) function copy_db_idx!(A::Array2B, B::Array2B)
                        A[ix, iy, iz] = B[ix, iy, iz]
                        return
                    end)
                    @test !occursin("onthefly", s)
                    @test !occursin("double_buffering_opt", s)
                end;
            end;
            @testset "swap_double_buffers" begin
                @parallel function step_swap!(Pt, A)
                    @all(Pt) = @all(A) + 1.0
                    return
                end
                @testset "swap emitted in launch" begin
                    s = @prettystring(1, @parallel step_swap!(Pt, A))
                    @test occursin("double_buffer_args", s)
                    @test occursin("isdefined", s)
                    @test occursin(".out", s)
                    @test occursin(".in", s)
                    @test occursin("setglobal!", s)
                end;
                @testset "swap_double_buffers=false suppresses swap" begin
                    s = @prettystring(1, @parallel swap_double_buffers=false step_swap!(Pt, A))
                    @test !occursin("double_buffer_args", s)
                    @test !occursin("setglobal!", s)
                end;
                @testset "runtime: swap works end-to-end" begin
                    @parallel function step_rt!(Pt, V, A, factor)
                        @all(Pt.in) = @all(A) + 1.0
                        @inn(V.in) = @inn(V.in) + factor * @all(Pt.in)
                        return
                    end
                    Pt_rt = @Field2B((8, 8, 8))
                    V_rt  = @XField2B((8, 8, 8))
                    A_rt  = @Field((8, 8, 8))
                    A_rt .= $FloatDefault(10.0) # Numbertype literals: Float64 literals would make the device broadcast operate on Float64 values (unsupported by Metal).
                    V_rt.in .= $FloatDefault(5.0)
                    @parallel step_rt!(Pt_rt, V_rt, A_rt, $FloatDefault(2.0)) # Numbertype argument: a Float64 kernel argument would make the kernel compute in Float64 (unsupported by Metal).
                    @test all(Array(Pt_rt.in) .== 11.0) # Compare on the host: comparing device array elements against a Float64 literal would promote the operation to Float64 on the device (unsupported by Metal).
                    @test all(Array(V_rt.in[2:end-1,2:end-1,2:end-1]) .== 27.0)
                end;
            end;
            @static if $package != $PKG_POLYESTER # Enzyme does not support Polyester.
              @testset "@parallel ∇" begin
                  call = @prettystring(1, @parallel ∇=B->B̄ f!(A, B, a))
                  @test occursin("ParallelStencil.ParallelKernel.AD.autodiff_deferred!(Enzyme.Reverse, f!, Enzyme.Const(A), Enzyme.DuplicatedNoNeed(B, B̄), Enzyme.Const(a))", call)
                  call = @prettystring(1, @parallel ∇=(A->Ā, B->B̄) f!(A, B, a))
                  @test occursin("ParallelStencil.ParallelKernel.AD.autodiff_deferred!(Enzyme.Reverse, f!, Enzyme.DuplicatedNoNeed(A, Ā), Enzyme.DuplicatedNoNeed(B, B̄), Enzyme.Const(a))", call)
                  call = @prettystring(1, @parallel ∇=(A->Ā, B->B̄) ad_mode=Enzyme.Forward f!(A, B, a))
                  @test occursin("ParallelStencil.ParallelKernel.AD.autodiff_deferred!(Enzyme.Forward, f!, Enzyme.DuplicatedNoNeed(A, Ā), Enzyme.DuplicatedNoNeed(B, B̄), Enzyme.Const(a))", call)
                  call = @prettystring(1, @parallel ∇=(A->Ā, B->B̄) ad_mode=Enzyme.Forward ad_annotations=(Duplicated=B) f!(A, B, a))
                  @test occursin("ParallelStencil.ParallelKernel.AD.autodiff_deferred!(Enzyme.Forward, f!, Enzyme.DuplicatedNoNeed(A, Ā), Enzyme.Duplicated(B, B̄), Enzyme.Const(a))", call)
                  call = @prettystring(1, @parallel ∇=(A->Ā, B->B̄) ad_mode=Enzyme.Forward ad_annotations=(Duplicated=(B,A), Active=b) f!(A, B, a, b))
                  @test occursin("ParallelStencil.ParallelKernel.AD.autodiff_deferred!(Enzyme.Forward, f!, Enzyme.Duplicated(A, Ā), Enzyme.Duplicated(B, B̄), Enzyme.Const(a), Enzyme.Active(b))", call)
                  call = @prettystring(1, @parallel ∇=(V.x->V̄.x, V.y->V̄.y) f!(V.x, V.y, a))
                  @test occursin("ParallelStencil.ParallelKernel.AD.autodiff_deferred!(Enzyme.Reverse, f!, Enzyme.DuplicatedNoNeed(V.x, V̄.x), Enzyme.DuplicatedNoNeed(V.y, V̄.y), Enzyme.Const(a))", call)
                  @static if $package == $PKG_KERNELABSTRACTIONS
                      call = @prettystring(2, @parallel ∇=B->B̄ f!(A, B, a))
                      @test occursin("fname = f!", call)
                  end
                end;
            end;
            @testset "AD + double buffering error" begin
                @parallel function f_db!(Pt, A)
                    @all(Pt) = @all(A) + 1.0
                    return
                end
                call = @prettystring(1, @parallel ∇=(Pt->Pt̄) f_db!(Pt, A))
                @test occursin("double_buffer_args", call)
                @test occursin("ArgumentError", call)
                @test occursin("automatic differentiation", call)
            end;
            @testset "@parallel <kernel>" begin
                @testset "N substitution | ndims tuple expansion" begin
                    @testset "N substitution (N=3)" begin
                        expansion = @prettystring(1, @parallel N=3 f(A::Data.Array{N}, B::Data.Array{N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{3}, B::Data.Array{3},", expansion)
                    end;
                    @testset "N substitution (N=2)" begin
                        expansion = @prettystring(1, @parallel N=2 f(A::Data.Array{N}, B::Data.Array{N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{2}, B::Data.Array{2},", expansion)
                    end;
                    @testset "N substitution (N=1)" begin
                        expansion = @prettystring(1, @parallel N=1 f(A::Data.Array{N}, B::Data.Array{N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{1}, B::Data.Array{1},", expansion)
                    end;
                    @testset "N substitution (N=ndims)" begin
                        expansion = @prettystring(1, @parallel N=ndims f(A::Data.Array{N}, B::Data.Array{N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{3}, B::Data.Array{3},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=ndims+2)" begin
                        expansion = @prettystring(1, @parallel ndims=2 N=ndims+2 f(A::Data.Array{N}, B::Data.Array{N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{4}, B::Data.Array{4},", expansion)
                    end;
                    @testset "ndims tuple expansion (ndims=(1,2,3), N=ndims)" begin
                        expansion = @prettystring(2, @parallel ndims=(1,2,3) N=ndims f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("@parallel ndims = 1 function f(A::Data.Array{T, 1}, B::Data.Array{T, 1},", expansion)
                        @test occursin("@parallel ndims = 2 function f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                        @test occursin("@parallel ndims = 3 function f(A::Data.Array{T, 3}, B::Data.Array{T, 3},", expansion)
                    end;
                    @testset "ndims tuple expansion (ndims=(1,3), N=ndims.+1)" begin
                        expansion = @prettystring(2, @parallel ndims=(1,3) N=ndims.+1 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("@parallel ndims = 1 function f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                        @test occursin("@parallel ndims = 3 function f(A::Data.Array{T, 4}, B::Data.Array{T, 4},", expansion)
                        @test !occursin("@parallel ndims = 2", expansion)
                    end;
                end;
                @testset "inbounds" begin
                    expansion = @prettystring(1, @parallel_indices (ix) inbounds=true f(A) = (2*A; return))
                    @test occursin("Base.@inbounds begin", expansion)
                    expansion = @prettystring(1, @parallel_indices (ix) inbounds=false f(A) = (2*A; return))
                    @test !occursin("Base.@inbounds begin", expansion)
                    expansion = @prettystring(1, @parallel_indices (ix) f(A) = (2*A; return))
                    @test !occursin("Base.@inbounds begin", expansion)
                end
                @testset "addition of range arguments" begin
                    expansion = @gorgeousstring(1, @parallel f(A, B, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                    @test occursin("f(A, B, c::T, ranges::Tuple{UnitRange, UnitRange, UnitRange}, rangelength_x::Int64, rangelength_y::Int64, rangelength_z::Int64", expansion)
                end
                @static if $package != $PKG_KERNELABSTRACTIONS
                    @testset "memopt (2D)" begin
                        expansion = @gorgeousstring @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 loopsize=3 function d2_memopt_decl_indices!(A2, A)
                            if (1 < iy < size(A2, 2))
                                A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                            end
                            return
                        end
                        @test occursin("function d2_memopt_decl_indices!(A2, A", expansion)
                        @test occursin("A2[ix, iy]", expansion)
                        @test occursin("A[ix, iy + 1]", expansion)
                        @test !occursin("A2[ix, iy, iz]", expansion)
                        @test !occursin("useshmemhalos", expansion)
                        expansion = @gorgeousstring @parallel ndims=2 memopt=true optvars=B loopdim=2 loopsize=3 function d2_memopt_decl_kernel!(A2, B)
                            FiniteDifferences2D.@inn(A2) = FiniteDifferences2D.@d2_yi(B)
                            return
                        end
                        @test occursin("function d2_memopt_decl_kernel!(A2, B", expansion)
                        @test occursin("A2[ix + 1, iy + 1]", expansion)
                        @test occursin("B[ix + 1, iy + 2]", expansion)
                        @test !occursin("A2[ix + 1, iy + 1, iz + 1]", expansion)
                        @test !occursin("useshmemhalos", expansion)
                    end;
                end
                # NOTE: KernelAbstractions intentionally leaves convenience modules like Data.Device undefined; these checks only validate macro expansion shapes.
                $(interpolate(:__T__, ARRAYTYPES, :(
                    @testset "Data.__T__ to Data.Device.__T__" begin
                        @static if @isgpu($package)
                            expansion = @prettystring(1, @parallel double_buffering_opt=false f(A::Data.__T__, B::Data.__T__, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                            @test occursin("f(A::Data.Device.__T__, B::Data.Device.__T__,", expansion)
                        end
                    end
                )))
                $(interpolate(:__T__, FIELDTYPES, :(
                    @testset "Data.Fields.__T__ to Data.Fields.Device.__T__" begin
                        @static if @isgpu($package)
                            expansion = @prettystring(1, @parallel double_buffering_opt=false f(A::Data.Fields.__T__, B::Data.Fields.__T__, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                            @test occursin("f(A::Data.Fields.Device.__T__, B::Data.Fields.Device.__T__,", expansion)
                        end
                    end
                )))
                # NOTE: the following GPU tests fail, because the Fields module cannot be imported.
                # @testset "Fields.Field to Data.Fields.Device.Field" begin
                #     @static if @isgpu($package)
                #             import .Data.Fields
                #             expansion = @prettystring(1, @parallel f(A::Fields.Field, B::Fields.Field, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                #             @test occursin("f(A::Data.Fields.Device.Field, B::Data.Fields.Device.Field,", expansion)
                #     end
                # end
                # @testset "Field to Data.Fields.Device.Field" begin
                #     @static if @isgpu($package)
                #             using .Data.Fields
                #             expansion = @prettystring(1, @parallel f(A::Field, B::Field, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                #             @test occursin("f(A::Data.Fields.Device.Field, B::Data.Fields.Device.Field,", expansion)
                #     end
                # end
                $(interpolate(:__T__, ARRAYTYPES, :(
                    @testset "TData.__T__ to TData.Device.__T__" begin
                        @static if @isgpu($package)
                            expansion = @prettystring(1, @parallel double_buffering_opt=false f(A::TData.__T__, B::TData.__T__, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                            @test occursin("f(A::TData.Device.__T__, B::TData.Device.__T__,", expansion)
                        end
                    end
                )))
                $(interpolate(:__T__, FIELDTYPES, :(
                    @testset "TData.Fields.__T__ to TData.Fields.Device.__T__" begin
                        @static if @isgpu($package)
                            expansion = @prettystring(1, @parallel double_buffering_opt=false f(A::TData.Fields.__T__, B::TData.Fields.__T__, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                            @test occursin("f(A::TData.Fields.Device.__T__, B::TData.Fields.Device.__T__,", expansion)
                        end
                    end
                )))
                # NOTE: the following GPU tests fail, because the Fields module cannot be imported.
                # @testset "Fields.Field to TData.Fields.Device.Field" begin
                #     @static if @isgpu($package)
                #             import .TData.Fields
                #             expansion = @prettystring(1, @parallel f(A::Fields.Field, B::Fields.Field, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                #             @test occursin("f(A::TData.Fields.Device.Field, B::TData.Fields.Device.Field,", expansion)
                #     end
                # end
                # @testset "Field to TData.Fields.Device.Field" begin
                #     @static if @isgpu($package)
                #             using .TData.Fields
                #             expansion = @prettystring(1, @parallel f(A::Field, B::Field, c::T) where T <: Integer = (@all(A) = @all(B)^c; return))
                #             @test occursin("f(A::TData.Fields.Device.Field, B::TData.Fields.Device.Field,", expansion)
                #     end
                # end
                @testset "@parallel <kernel> (3D)" begin
                    A  = @zeros(4, 5, 6)
                    @parallel function write_indices!(A)
                        @all(A) = $ix + ($iy-1)*size(A,1) + ($iz-1)*size(A,1)*size(A,2); # NOTE: $ix, $iy, $iz come from ParallelStencil.INDICES.
                        return
                    end
                    @parallel write_indices!(A);
                    @test all(Array(A) .== [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)])
                end
                @testset "@parallel <kernel> (3D; on-the-fly)" begin
                    nx, ny, nz = 32, 8, 8
                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                    T      = @zeros(nx, ny, nz);
                    T2     = @zeros(nx, ny, nz);
                    T2_ref = @zeros(nx, ny, nz);
                    Ci     = @ones(nx, ny, nz);
                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                    @parallel function diffusion3D_step!(T2, T, Ci, lam::Data.Number, dt::$FloatDefault, _dx, _dy, _dz)
                        @all(qx)   = -lam*@d_xi(T)*_dx                                          # Fourier's law of heat conduction
                        @all(qy)   = -lam*@d_yi(T)*_dy                                          # ...
                        @all(qz)   = -lam*@d_zi(T)*_dz                                          # ...
                        @all(dTdt) = @inn(Ci)*(-@d_xa(qx)*_dx - @d_ya(qy)*_dy - @d_za(qz)*_dz)  # Conservation of energy
                        @inn(T2)   = @inn(T) + dt*@all(dTdt)                                    # Update of temperature
                        return
                    end
                    @parallel diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*Ci[2:end-1,2:end-1,2:end-1].*(
                                              ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                            );
                    @test all(Array(T2) .== Array(T2_ref))
                end
                @static if $package in [$PKG_CUDA, $PKG_AMDGPU] # TODO add support for Metal
                    $(interpolate(:__padding__, (false, package!=PKG_POLYESTER), :( #TODO: this needs to be restored to (false, true) when Polyester supports padding.
                        @testset "(padding=$__padding__)" begin
                            @testset "@parallel memopt <kernel> (nx, ny, nz = x .* threads)" begin # NOTE: the following does not work for some reason: (nx, ny, nz = ($nx, $ny, $nz))" for (nx, ny, nz) in ((32, 8, 9), (32, 8, 8), (31, 7, 9), (33, 9, 9), (33, 7, 8))
                                nxyz = (32, 8, 8)
                                # threads      = (8, 4, 1)
                                # blocks       = ceil.(Int, (nx/threads[1], ny/threads[2], nz/LOOPSIZE))
                                # shmem        = (threads[1]+2)*(threads[2]+2)*sizeof(Float64)
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=0:0)" begin
                                    A  = @Field(nxyz);
                                    A2 = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 optvars=A optranges=(A=(0:0,0:0,0:0),) function copy_memopt!(A2, A)
                                        A2[ix,iy,iz] = A[ix,iy,iz]
                                        return
                                    end
                                    @parallel memopt=true copy_memopt!(A2, A);
                                    @test all(Array(A2) .== Array(A))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=0:0)" begin
                                    A  = @Field(nxyz);
                                    A2 = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel memopt=true loopsize=3 optvars=A optranges=(A=(0:0,0:0,0:0),) function copy_memopt!(A2, A)
                                        @all(A2) = @all(A)
                                        return
                                    end
                                    @parallel memopt=true copy_memopt!(A2, A);
                                    @test all(Array(A2) .== Array(A))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=(0:0, 0:0, -1:1); z-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function d2_memopt!(A2, A)
                                        if (iz>1 && iz<size(A2,3))
                                            A2[ix,iy,iz] = A[ix,iy,iz+1] - 2*A[ix,iy,iz] + A[ix,iy,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A);
                                    A2_ref[:,:,2:end-1] .= A[:,:,3:end] .- 2*A[:,:,2:end-1] .+ A[:,:,1:end-2];
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=(0:0, -1:1, 0:0); y-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true function d2_memopt!(A2, A)
                                        if (iy>1 && iy<size(A2,2))
                                            A2[ix,iy,iz] = A[ix,iy+1,iz] - 2*A[ix,iy,iz] + A[ix,iy-1,iz]
                                        end
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A);
                                    A2_ref[:,2:end-1,:] .= A[:,3:end,:] .- 2*A[:,2:end-1,:] .+ A[:,1:end-2,:];
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=(1:1, 1:1, 0:2); z-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel memopt=true loopsize=3 function d2_memopt!(A2, A)
                                        @inn(A2) = @d2_zi(A)
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A);
                                    A2_ref[2:end-1,2:end-1,2:end-1] .= (A[2:end-1,2:end-1,3:end] .- A[2:end-1,2:end-1,2:end-1]) .- (A[2:end-1,2:end-1,2:end-1] .- A[2:end-1,2:end-1,1:end-2]);
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=(1:1, 0:2, 1:1); y-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel memopt=true loopsize=3 function d2_memopt!(A2, A)
                                        @inn(A2) = @d2_yi(A)
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A);
                                    A2_ref[2:end-1,2:end-1,2:end-1] .= (A[2:end-1,3:end,2:end-1] .- A[2:end-1,2:end-1,2:end-1]) .- (A[2:end-1,2:end-1,2:end-1] .- A[2:end-1,1:end-2,2:end-1]);
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=-1:1)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @Field(nxyz, @ones);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz)
                                        if (1<ix<size(T2,1) && 1<iy<size(T2,2) && 1<iz<size(T2,3))
                                            T2[ix,iy,iz] = T[ix,iy,iz] + dt*(Ci[ix,iy,iz]*(
                                                            - ((-lam*(T[ix+1,iy,iz] - T[ix,iy,iz])*_dx) - (-lam*(T[ix,iy,iz] - T[ix-1,iy,iz])*_dx))*_dx
                                                            - ((-lam*(T[ix,iy+1,iz] - T[ix,iy,iz])*_dy) - (-lam*(T[ix,iy,iz] - T[ix,iy-1,iz])*_dy))*_dy
                                                            - ((-lam*(T[ix,iy,iz+1] - T[ix,iy,iz])*_dz) - (-lam*(T[ix,iy,iz] - T[ix,iy,iz-1])*_dz))*_dz)
                                                            );
                                        end
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(Ci[2:end-1,2:end-1,2:end-1].*(
                                                            - ((.-lam.*(T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]).*_dx) .- (.-lam.*(T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1]).*_dx)).*_dx
                                                            - ((.-lam.*(T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]).*_dy) .- (.-lam.*(T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1]).*_dy)).*_dy
                                                            - ((.-lam.*(T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]).*_dz) .- (.-lam.*(T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2]).*_dz)).*_dz)
                                                            );
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=0:2)" begin
                                    lam=dt=_dx=_dy=_dz = 1
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @Field(nxyz, @ones);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz)
                                        @inn(T2) = @inn(T) + dt*(lam*@inn(Ci)*(@d2_xi(T)*_dx^2 + @d2_yi(T)*_dy^2 + @d2_zi(T)*_dz^2))
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*Ci[2:end-1,2:end-1,2:end-1].*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            );
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=(-4:-1, 2:2, -2:3); x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function higher_order_memopt!(A2, A)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, A);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=0:2; on-the-fly)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @Field(nxyz, @ones);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step!(T2, T, Ci, lam::Data.Number, dt::$FloatDefault, _dx, _dy, _dz)
                                        @all(qx)   = -lam*@d_xi(T)*_dx                                          # Fourier's law of heat conduction
                                        @all(qy)   = -lam*@d_yi(T)*_dy                                          # ...
                                        @all(qz)   = -lam*@d_zi(T)*_dz                                          # ...
                                        @all(dTdt) = @inn(Ci)*(-@d_xa(qx)*_dx - @d_ya(qy)*_dy - @d_za(qz)*_dz)  # Conservation of energy
                                        @inn(T2)   = @inn(T) + dt*@all(dTdt)                                    # Update of temperature
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*Ci[2:end-1,2:end-1,2:end-1].*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            );
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=0:0; 2 arrays)" begin
                                    A  = @Field(nxyz);
                                    A2 = @Field(nxyz);
                                    B  = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(B,1) + (iz-1)*size(B,1)*size(B,2) for ix=1:size(B,1), iy=1:size(B,2), iz=1:size(B,3)].^3);
                                    @parallel memopt=true loopsize=3 optvars=(A, B) optranges=(A=(0:0,0:0,0:0), B=(0:0,0:0,0:0)) function copy_memopt!(A2, A, B)
                                        @all(A2) = @all(A) + @all(B)
                                        return
                                    end
                                    @parallel memopt=true copy_memopt!(A2, A, B);
                                    @test all(Array(A2) .== Array(A) .+ Array(B))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt; 2 arrays, z-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @XXYYZField(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(B,1) + (iz-1)*size(B,1)*size(B,2) for ix=1:size(B,1), iy=1:size(B,2), iz=1:size(B,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function d2_memopt!(A2, A, B)
                                        if (iz>1 && iz<size(A2,3))
                                            A2[ix,iy,iz] = A[ix,iy,iz+1] - 2*A[ix,iy,iz] + A[ix,iy,iz-1] + B[ix,iy,iz] - B[ix,iy,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A, B);
                                    A2_ref[:,:,2:end-1] .= A[:,:,3:end] .- 2*A[:,:,2:end-1] .+ A[:,:,1:end-2] .+ B[:,:,2:end] .- B[:,:,1:end-1];
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt; 2 arrays, y-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(B,1) + (iz-1)*size(B,1)*size(B,2) for ix=1:size(B,1), iy=1:size(B,2), iz=1:size(B,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function d2_memopt!(A2, A, B)
                                        if (iy>1 && iy<size(A2,2))
                                            A2[ix,iy,iz] = A[ix,iy+1,iz] - 2*A[ix,iy,iz] + A[ix,iy-1,iz] + B[ix,iy+1,iz] - 2*B[ix,iy,iz] + B[ix,iy-1,iz]
                                        end
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A, B);
                                    A2_ref[:,2:end-1,:] .= (((A[:,3:end,:] .- 2*A[:,2:end-1,:]) .+ A[:,1:end-2,:] .+ B[:,3:end,:]) .- 2*B[:,2:end-1,:]) .+ B[:,1:end-2,:];
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt; 2 arrays, x-stencil)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @XYYZZField(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(B,1) + (iz-1)*size(B,1)*size(B,2) for ix=1:size(B,1), iy=1:size(B,2), iz=1:size(B,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true function d2_memopt!(A2, A, B)
                                        if (ix>1 && ix<size(A2,1))
                                            A2[ix,iy,iz] = A[ix+1,iy,iz] - 2*A[ix,iy,iz] + A[ix-1,iy,iz] + B[ix,iy,iz] - B[ix-1,iy,iz]
                                        end
                                        return
                                    end
                                    @parallel memopt=true d2_memopt!(A2, A, B);
                                    A2_ref[2:end-1,:,:] .= A[3:end,:,:] .- 2*A[2:end-1,:,:] .+ A[1:end-2,:,:] .+ B[2:end,:,:] .- B[1:end-1,:,:];
                                    @test all(Array(A2) .== Array(A2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt; 2 arrays, x-y-z- + z-stencil)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @XXYYZField(nxyz);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    copy!(Ci, 2 .* [ix + (iy-1)*size(Ci,1) + (iz-1)*size(Ci,1)*size(Ci,2) for ix=1:size(Ci,1), iy=1:size(Ci,2), iz=1:size(Ci,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step_modified!(T2, T, Ci, lam, dt, _dx, _dy, _dz)
                                        @inn(T2) = @inn(T) + dt*(lam*@d_zi(Ci)*(@d2_xi(T)*_dx^2 + @d2_yi(T)*_dy^2 + @d2_zi(T)*_dz^2))
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step_modified!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*(Ci[2:end-1,2:end-1,2:end] .- Ci[2:end-1,2:end-1,1:end-1]).*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            );
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt; 2 arrays, x-y-z- + x-stencil)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @XYYZZField(nxyz);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    copy!(Ci, 2 .* [ix + (iy-1)*size(Ci,1) + (iz-1)*size(Ci,1)*size(Ci,2) for ix=1:size(Ci,1), iy=1:size(Ci,2), iz=1:size(Ci,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step_modified!(T2, T, Ci, lam, dt, _dx, _dy, _dz)
                                        @inn(T2) = @inn(T) + dt*(lam*@d_xi(Ci)*(@d2_xi(T)*_dx^2 + @d2_yi(T)*_dy^2 + @d2_zi(T)*_dz^2))
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step_modified!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*(Ci[2:end,2:end-1,2:end-1] .- Ci[1:end-1,2:end-1,2:end-1]).*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            );
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt; 3 arrays, x-y-z- + y- + x-stencil)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @XYYZZField(nxyz);
                                    B      = @Field(nxyz);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    copy!(Ci, 2 .* [ix + (iy-1)*size(Ci,1) + (iz-1)*size(Ci,1)*size(Ci,2) for ix=1:size(Ci,1), iy=1:size(Ci,2), iz=1:size(Ci,3)].^3);
                                    copy!(B,  3 .* [ix + (iy-1)*size(B,1) + (iz-1)*size(B,1)*size(B,2) for ix=1:size(B,1), iy=1:size(B,2), iz=1:size(B,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step_modified!(T2, T, Ci, B, lam, dt, _dx, _dy, _dz)
                                        @inn(T2) = @inn(T) + dt*(lam*@d_xi(Ci)*(@d2_xi(T)*_dx^2 + @d2_yi(T)*_dy^2 + @d2_zi(T)*_dz^2)) + @d2_yi(B)
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step_modified!(T2, T, Ci, B, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*(Ci[2:end,2:end-1,2:end-1] .- Ci[1:end-1,2:end-1,2:end-1]).*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            ) + ((B[2:end-1,3:end  ,2:end-1] .- B[2:end-1,2:end-1,2:end-1]) .- (B[2:end-1,2:end-1,2:end-1] .- B[2:end-1,1:end-2,2:end-1]));
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=(-4:-1, 2:2, -2:3); 3 arrays, x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    B2     = @Field(nxyz);
                                    B2_ref = @Field(nxyz);
                                    C      = @Field(nxyz);
                                    C2     = @Field(nxyz);
                                    C2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(C, 3 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix-1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz-2>=1 && iz+3<=size(B2,3))
                                            B2[ix-1,iy+2,iz] = B[ix-1,iy+2,iz+3] - 2*B[ix-3,iy+2,iz] + B[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-2>=1 && iz+3<=size(C2,3))
                                            C2[ix-1,iy+2,iz] = C[ix-1,iy+2,iz+3] - 2*C[ix-3,iy+2,iz] + C[ix-4,iy+2,iz-2]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, B2, C2, A, B, C);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    B2_ref[5:end-1,3:end,3:end-3] .= B[5:end-1,3:end,6:end] .- 2*B[3:end-3,3:end,3:end-3] .+ B[2:end-4,3:end,1:end-5];
                                    C2_ref[5:end-1,3:end,3:end-3] .= C[5:end-1,3:end,6:end] .- 2*C[3:end-3,3:end,3:end-3] .+ C[2:end-4,3:end,1:end-5];
                                    @test all(Array(A2) .== Array(A2_ref))
                                    @test all(Array(B2) .== Array(B2_ref))
                                    @test all(Array(C2) .== Array(C2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=(A=(-4:-1, 2:2, -2:3), B=(-4:-1, 2:2, 1:2), C=(-4:-1, 2:2, -1:0)); 3 arrays, x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    B2     = @Field(nxyz);
                                    B2_ref = @Field(nxyz);
                                    C      = @Field(nxyz);
                                    C2     = @Field(nxyz);
                                    C2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(C, 3 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix-1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix-1,iy+2,iz+1] = B[ix-1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-4>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-3,iy+2,iz-1] + C[ix-4,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, B2, C2, A, B, C);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    B2_ref[5:end-1,3:end,2:end-1] .= B[5:end-1,3:end,3:end] .- 2*B[3:end-3,3:end,2:end-1] .+ B[2:end-4,3:end,2:end-1];
                                    C2_ref[5:end-1,3:end,1:end-1] .= C[5:end-1,3:end,2:end] .- 2*C[3:end-3,3:end,1:end-1] .+ C[2:end-4,3:end,1:end-1];
                                    @test all(Array(A2) .== Array(A2_ref))
                                    @test all(Array(B2) .== Array(B2_ref))
                                    @test all(Array(C2) .== Array(C2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)); 3 arrays, x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    B2     = @Field(nxyz);
                                    B2_ref = @Field(nxyz);
                                    C      = @Field(nxyz);
                                    C2     = @Field(nxyz);
                                    C2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(C, 3 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, B2, C2, A, B, C);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    B2_ref[7:end-1,3:end,2:end-1] .= B[7:end-1,3:end,3:end] .- 2*B[3:end-5,3:end,2:end-1] .+ B[2:end-6,3:end,2:end-1];
                                    C2_ref[2:end-1,3:end,1:end-1] .= C[2:end-1,3:end,2:end] .- 2*C[2:end-1,3:end,1:end-1] .+ C[2:end-1,3:end,1:end-1];
                                    @test all(Array(A2) .== Array(A2_ref))
                                    @test all(Array(B2) .== Array(B2_ref))
                                    @test all(Array(C2) .== Array(C2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, optvars=(A, C), loopdim=3, loopsize=3, optranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)); stencilranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)), 3 arrays, x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    B2     = @Field(nxyz);
                                    B2_ref = @Field(nxyz);
                                    C      = @Field(nxyz);
                                    C2     = @Field(nxyz);
                                    C2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(C, 3 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    kernel = @gorgeousstring @parallel_indices (ix,iy,iz) memopt=true optvars=(A, C) loopdim=3 loopsize=3 optranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)) function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @static if $package == $PKG_CUDA
                                        @test occursin("loopoffset = (((CUDA.blockIdx()).z - 1) * 3 + (ranges[3])[1]) - 1", kernel) # Alternative: @test occursin("loopoffset = ((CUDA.blockIdx()).z - 1) * 3", kernel)
                                    elseif $package == $PKG_AMDGPU
                                        @test occursin("loopoffset = (((AMDGPU.workgroupIdx()).z - 1) * 3 + (ranges[3])[1]) - 1", kernel) # Alternative: @test occursin("loopoffset = ((AMDGPU.workgroupIdx()).z - 1) * 3", kernel)
                                    elseif $package == $PKG_METAL
                                        @test occursin("loopoffset = (((Metal.threadgroup_position_in_grid_3d()).z - 1) * 3 + (ranges[3])[1]) - 1", kernel) # Alternative: @test occursin("loopoffset = ((Metal.threadgroup_position_in_grid_3d()).z - 1) * 3", kernel)
                                    end
                                    @test occursin("for i = -4:3", kernel)
                                    @test occursin("iz = i + loopoffset", kernel) # Alternative: @test occursin("tz = i + loopoffset", kernel)
                                    @test occursin("A2[ix - 1, iy + 2, iz] = (A_ixm1_iyp2_izp3 - 2A_ixm3_iyp2_iz) + A_ixm4_iyp2_izm2", kernel)
                                    @test occursin("B2[ix + 1, iy + 2, iz + 1] = (B[ix + 1, iy + 2, iz + 2] - 2 * B[ix - 3, iy + 2, iz + 1]) + B[ix - 4, iy + 2, iz + 1]", kernel)
                                    @test occursin("C2[ix - 1, iy + 2, iz - 1] = (C_ixm1_iyp2_iz - 2C_ixm1_iyp2_izm1) + C_ixm1_iyp2_izm1", kernel)
                                    @parallel_indices (ix,iy,iz) memopt=true optvars=(A, C) loopdim=3 loopsize=3 optranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)) function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, B2, C2, A, B, C);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    B2_ref[7:end-1,3:end,2:end-1] .= B[7:end-1,3:end,3:end] .- 2*B[3:end-5,3:end,2:end-1] .+ B[2:end-6,3:end,2:end-1];
                                    C2_ref[2:end-1,3:end,1:end-1] .= C[2:end-1,3:end,2:end] .- 2*C[2:end-1,3:end,1:end-1] .+ C[2:end-1,3:end,1:end-1];
                                    @test all(Array(A2) .== Array(A2_ref))
                                    @test all(Array(B2) .== Array(B2_ref))
                                    @test all(Array(C2) .== Array(C2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, optvars=(A, C), loopdim=3, loopsize=3, optranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)); stencilranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)), 3 arrays, x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    B2     = @Field(nxyz);
                                    B2_ref = @Field(nxyz);
                                    C      = @Field(nxyz);
                                    C2     = @Field(nxyz);
                                    C2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(C, 3 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    kernel = @gorgeousstring @parallel_indices (ix,iy,iz) memopt=true optvars=(A, C) loopdim=3 loopsize=3 optranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)) function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @static if $package == $PKG_CUDA
                                        @test occursin("loopoffset = (((CUDA.blockIdx()).z - 1) * 3 + (ranges[3])[1]) - 1", kernel) # Alternative: @test occursin("loopoffset = ((CUDA.blockIdx()).z - 1) * 3", kernel)
                                    elseif $package == $PKG_AMDGPU
                                        @test occursin("loopoffset = (((AMDGPU.workgroupIdx()).z - 1) * 3 + (ranges[3])[1]) - 1", kernel) # Alternative: @test occursin("loopoffset = ((AMDGPU.workgroupIdx()).z - 1) * 3", kernel)
                                    elseif $package == $PKG_METAL
                                        @test occursin("loopoffset = (((Metal.threadgroup_position_in_grid_3d()).z - 1) * 3 + (ranges[3])[1]) - 1", kernel) # Alternative: @test occursin("loopoffset = ((Metal.threadgroup_position_in_grid_3d()).z - 1) * 3", kernel)
                                    end
                                    @test occursin("for i = -4:3", kernel)
                                    @test occursin("iz = i + loopoffset", kernel) # Alternative: @test occursin("tz = i + loopoffset", kernel)
                                    @test occursin("A2[ix - 1, iy + 2, iz] = (A_ixm1_iyp2_izp3 - 2A_ixm3_iyp2_iz) + A_ixm4_iyp2_izm2", kernel)
                                    @test occursin("B2[ix + 1, iy + 2, iz + 1] = (B[ix + 1, iy + 2, iz + 2] - 2 * B[ix - 3, iy + 2, iz + 1]) + B[ix - 4, iy + 2, iz + 1]", kernel)
                                    @test occursin("C2[ix - 1, iy + 2, iz - 1] = (C_ixm1_iyp2_iz - 2C_ixm1_iyp2_izm1) + C_ixm1_iyp2_izm1", kernel)
                                    @parallel_indices (ix,iy,iz) memopt=true optvars=(A, C) loopdim=3 loopsize=3 optranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)) function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, B2, C2, A, B, C);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    B2_ref[7:end-1,3:end,2:end-1] .= B[7:end-1,3:end,3:end] .- 2*B[3:end-5,3:end,2:end-1] .+ B[2:end-6,3:end,2:end-1];
                                    C2_ref[2:end-1,3:end,1:end-1] .= C[2:end-1,3:end,2:end] .- 2*C[2:end-1,3:end,1:end-1] .+ C[2:end-1,3:end,1:end-1];
                                    @test all(Array(A2) .== Array(A2_ref))
                                    @test all(Array(B2) .== Array(B2_ref))
                                    @test all(Array(C2) .== Array(C2_ref))
                                end
                                @testset "@parallel_indices <kernel> (3D, memopt, optvars=(A, B), loopdim=3, loopsize=3, optranges=(A=(-1:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:1)); stencilranges=(A=(-4:-1, 2:2, -2:3), B=(-4:1, 2:2, 1:2), C=(-1:-1, 2:2, -1:0)), 3 arrays, x-z-stencil, y-shift)" begin
                                    A      = @Field(nxyz);
                                    A2     = @Field(nxyz);
                                    A2_ref = @Field(nxyz);
                                    B      = @Field(nxyz);
                                    B2     = @Field(nxyz);
                                    B2_ref = @Field(nxyz);
                                    C      = @Field(nxyz);
                                    C2     = @Field(nxyz);
                                    C2_ref = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(B, 2 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    copy!(C, 3 .* [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    kernel = @gorgeousstring @parallel_indices (ix,iy,iz) memopt=true optvars=(A, B) loopdim=3 loopsize=3 optranges=(A=(-1:-1, 2:2, -2:3), B=(-4:-3, 2:2, 1:1)) function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @test occursin("A2[ix - 1, iy + 2, iz] = (A_ixm1_iyp2_izp3 - 2 * A[ix - 3, iy + 2, iz]) + A[ix - 4, iy + 2, iz - 2]", kernel)
                                    @test occursin("B2[ix + 1, iy + 2, iz + 1] = (B[ix + 1, iy + 2, iz + 2] - 2B_ixm3_iyp2_izp1) + B_ixm4_iyp2_izp1", kernel) # NOTE: when z is restricted to 1:1 then x cannot include +1, as else the x-y range does not include any z (result: IncoherentArgumentError: incoherent argument in memopt: optranges in z dimension do not include any array access.).
                                    @test occursin("C2[ix - 1, iy + 2, iz - 1] = (C[ix - 1, iy + 2, iz] - 2 * C[ix - 1, iy + 2, iz - 1]) + C[ix - 1, iy + 2, iz - 1]", kernel)
                                    @parallel_indices (ix,iy,iz) memopt=true optvars=(A, B) loopdim=3 loopsize=3 optranges=(A=(-1:-1, 2:2, -2:3), B=(-4:-3, 2:2, 1:1)) function higher_order_memopt!(A2, B2, C2, A, B, C)
                                        if (ix-4>1 && ix-1<size(A2,1) && iy+2>1 && iy+2<=size(A2,2) && iz-2>=1 && iz+3<=size(A2,3))
                                            A2[ix-1,iy+2,iz] = A[ix-1,iy+2,iz+3] - 2*A[ix-3,iy+2,iz] + A[ix-4,iy+2,iz-2]
                                        end
                                        if (ix-4>1 && ix+1<size(B2,1) && iy+2>1 && iy+2<=size(B2,2) && iz+1>=1 && iz+2<=size(B2,3))
                                            B2[ix+1,iy+2,iz+1] = B[ix+1,iy+2,iz+2] - 2*B[ix-3,iy+2,iz+1] + B[ix-4,iy+2,iz+1]
                                        end
                                        if (ix-1>1 && ix-1<size(C2,1) && iy+2>1 && iy+2<=size(C2,2) && iz-1>=1 && iz<=size(C2,3))
                                            C2[ix-1,iy+2,iz-1] = C[ix-1,iy+2,iz] - 2*C[ix-1,iy+2,iz-1] + C[ix-1,iy+2,iz-1]
                                        end
                                        return
                                    end
                                    @parallel memopt=true higher_order_memopt!(A2, B2, C2, A, B, C);
                                    A2_ref[5:end-1,3:end,3:end-3] .= A[5:end-1,3:end,6:end] .- 2*A[3:end-3,3:end,3:end-3] .+ A[2:end-4,3:end,1:end-5];
                                    B2_ref[7:end-1,3:end,2:end-1] .= B[7:end-1,3:end,3:end] .- 2*B[3:end-5,3:end,2:end-1] .+ B[2:end-6,3:end,2:end-1];
                                    C2_ref[2:end-1,3:end,1:end-1] .= C[2:end-1,3:end,2:end] .- 2*C[2:end-1,3:end,1:end-1] .+ C[2:end-1,3:end,1:end-1];
                                    @test all(Array(A2) .== Array(A2_ref))
                                    @test all(Array(B2) .== Array(B2_ref))
                                    @test all(Array(C2) .== Array(C2_ref))
                                end
                            end
                            @testset "@parallel memopt <kernel> (nx, ny, nz != x .* threads)" begin
                                nxyz = (33, 7, 8)
                                @testset "@parallel_indices <kernel> (3D, memopt, stencilranges=0:0)" begin
                                    A  = @Field(nxyz);
                                    A2 = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel_indices (ix,iy,iz) memopt=true loopsize=3 optvars=A optranges=(A=(0:0,0:0,0:0),) function copy_memopt!(A2, A)
                                        if ix>0 && ix<=size(A2,1) && iy>0 && iy<=size(A2,2) # TODO: needed when ranges is bigger than array
                                            A2[ix,iy,iz] = A[ix,iy,iz]
                                        end
                                        return
                                    end
                                    ranges = (1:64,1:64,1:8) # TODO: must be a multiple of the number of threads
                                    @parallel ranges memopt=true copy_memopt!(A2, A);
                                    @test all(Array(A2) .== Array(A))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=0:0)" begin
                                    A  = @Field(nxyz);
                                    A2 = @Field(nxyz);
                                    copy!(A, [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)].^3);
                                    @parallel memopt=true loopsize=3 optvars=A optranges=(A=(0:0,0:0,0:0),) function copy_memopt!(A2, A)
                                        @all(A2) = @all(A)
                                        return
                                    end
                                    @parallel memopt=true copy_memopt!(A2, A);
                                    @test all(Array(A2) .== Array(A))
                                end
                                @testset "@parallel <kernel> (3D, memopt, stencilranges=0:2)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @Field(nxyz, @ones);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz)
                                        @inn(T2) = @inn(T) + dt*(lam*@inn(Ci)*(@d2_xi(T)*_dx^2 + @d2_yi(T)*_dy^2 + @d2_zi(T)*_dz^2))
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*Ci[2:end-1,2:end-1,2:end-1].*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            );
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                                @testset "@parallel <kernel> (3D, memopt; 3 arrays, x-y-z- + y- + x-stencil)" begin
                                    lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                                    T      = @Field(nxyz);
                                    T2     = @Field(nxyz);
                                    T2_ref = @Field(nxyz);
                                    Ci     = @XYYZZField(nxyz);
                                    B      = @Field(nxyz);
                                    copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                                    copy!(Ci, 2 .* [ix + (iy-1)*size(Ci,1) + (iz-1)*size(Ci,1)*size(Ci,2) for ix=1:size(Ci,1), iy=1:size(Ci,2), iz=1:size(Ci,3)].^3);
                                    copy!(B,  3 .* [ix + (iy-1)*size(B,1) + (iz-1)*size(B,1)*size(B,2) for ix=1:size(B,1), iy=1:size(B,2), iz=1:size(B,3)].^3);
                                    @parallel memopt=true loopsize=3 function diffusion3D_step_modified!(T2, T, Ci, B, lam, dt, _dx, _dy, _dz)
                                        @inn(T2) = @inn(T) + dt*(lam*@d_xi(Ci)*(@d2_xi(T)*_dx^2 + @d2_yi(T)*_dy^2 + @d2_zi(T)*_dz^2)) + @d2_yi(B)
                                        return
                                    end
                                    @parallel memopt=true diffusion3D_step_modified!(T2, T, Ci, B, lam, dt, _dx, _dy, _dz);
                                    T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*(Ci[2:end,2:end-1,2:end-1] .- Ci[1:end-1,2:end-1,2:end-1]).*(
                                                            ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                            + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                            + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                            ) + ((B[2:end-1,3:end  ,2:end-1] .- B[2:end-1,2:end-1,2:end-1]) .- (B[2:end-1,2:end-1,2:end-1] .- B[2:end-1,1:end-2,2:end-1]));
                                    @test all(Array(T2) .== Array(T2_ref))
                                end
                            end
                        end
                    )))
                end
            end;
            @testset "@within" begin
                @test @prettystring(@within("@all", A)) == string(:(firstindex(A, 1) <= $ix  <= lastindex(A, 1) && (firstindex(A, 2) <= $iy  <= lastindex(A, 2) && firstindex(A, 3) <= $iz  <= lastindex(A, 3))))
                @test @prettystring(@within("@inn", A)) == string(:(firstindex(A, 1) <  $ixi <  lastindex(A, 1) && (firstindex(A, 2) <  $iyi <  lastindex(A, 2) && firstindex(A, 3) <  $izi <  lastindex(A, 3))))
            end;
            @testset "apply masks | handling padding (padding=false (default))" begin
                expansion = @prettystring(1, @parallel sum!(A, B) = (@all(A) = @all(A) + @all(B); return))
                @test occursin("if $ix_s <= size(A, 1) && ($iy_s <= size(A, 2) && $iz_s <= size(A, 3))", expansion)
                expansion = @prettystring(1, @parallel sum!(A, B) = (@inn(A) = @inn(A) + @inn(B); return))
                @test occursin("if $ix_s < size(A, 1) - 1 && ($iy_s < size(A, 2) - 1 && $iz_s < size(A, 3) - 1)", expansion)
                @test occursin("A[$ix_s + 1, $iy_s + 1, $iz_s + 1] = A[$ix_s + 1, $iy_s + 1, $iz_s + 1] + B[$ix_s + 1, $iy_s + 1, $iz_s + 1]", expansion)
            end;
            @testset "apply masks | handling padding (padding=true)" begin
                # The needles containing `end` in ref position are generated with the prettystring *function* from quoted mask
                # conditions (with the gensym index variables interpolated), so that they are rendered exactly like the expansion
                # on all Julia versions (reserving words like `end` are printed escaped only from Julia 1.13 on, but are unescaped
                # by prettystring). Note: with padding=true the *in* indices (ixi, iyi, izi) are substituted by the plain indices
                # (ix, iy, iz) in the expansion (see substitute_indices_inn), hence ix/iy/iz are also spliced for the @inn needle.
                mask_all_false = prettystring(:((A.indices[1])[1] <= $ix <= (A.indices[1])[end] && ((A.indices[2])[1] <= $iy <= (A.indices[2])[end] && (A.indices[3])[1] <= $iz <= (A.indices[3])[end])))
                expansion = @prettystring(1, @parallel padding=true sum!(A, B) = (@all(A) = @all(A) + @all(B); return))
                @test occursin("if $mask_all_false", expansion)
                mask_inn_false = prettystring(:((A.indices[1])[1] < $ix < (A.indices[1])[end] && ((A.indices[2])[1] < $iy < (A.indices[2])[end] && (A.indices[3])[1] < $iz < (A.indices[3])[end])))
                expansion = @prettystring(1, @parallel padding=true sum!(A, B) = (@inn(A) = @inn(A) + @inn(B); return))
                @test occursin("if $mask_inn_false", expansion)
                @test occursin("A.parent[$ix_s, $iy_s, $iz_s] = A.parent[$ix_s, $iy_s, $iz_s] + B.parent[$ix_s, $iy_s, $iz_s]", expansion)
            end;
            @reset_parallel_stencil()
        end;
        @testset "2. parallel macros (2D)" begin
            @require !@is_initialized()
            @init_parallel_stencil($package, $FloatDefault, 2, nonconst_metadata=true)
            @require @is_initialized()
            @static if $package in [$PKG_CUDA, $PKG_AMDGPU] # TODO add support for Metal
                    nxy = (32, 8)
                    @testset "@parallel_indices <kernel> (2D, memopt, stencilranges=(0:0,-1:1,0:0))" begin
                        A      = @zeros(nxy...)
                        A2     = @zeros(nxy...)
                        A2_ref = @zeros(nxy...)
                        copy!(A, [ix + (iy - 1) * size(A, 1) for ix=1:size(A, 1), iy=1:size(A, 2)].^3)
                        @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 function d2_memopt_indices!(A2, A)
                            if (1 < iy < size(A2, 2))
                                A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                            end
                            return
                        end
                        @parallel d2_memopt_indices!(A2, A)
                        A2_ref[:, 2:end-1] .= A[:, 3:end] .- 2 * A[:, 2:end-1] .+ A[:, 1:end-2]
                        @test all(Array(A2) .== Array(A2_ref))
                    end;
                    @testset "@parallel <kernel> (2D, memopt, stencilranges=(0:0,-1:1,0:0))" begin
                        # Use a dedicated caller module so @within and @inn come from the 2-D finite-difference macro set.
                        d2_memopt_kernel_ctx = @eval module $(gensym(:d2_memopt_kernel_ctx))
                            using ParallelStencil
                            using ParallelStencil.FiniteDifferences2D

                            @init_parallel_stencil($package, $FloatDefault, 2, nonconst_metadata=true)

                            const nxy = (32, 8)
                            A2     = @zeros(nxy...)
                            B      = @zeros(nxy...)
                            A2_ref = @zeros(nxy...)
                            copy!(B, [ix + (iy - 1) * size(B, 1) for ix=1:size(B, 1), iy=1:size(B, 2)].^3)

                            @parallel ndims=2 memopt=true optvars=B loopdim=2 function d2_memopt_kernel!(A2, B)
                                @inn(A2) = @d2_yi(B)
                                return
                            end

                            @parallel d2_memopt_kernel!(A2, B)
                            A2_ref[2:end-1, 2:end-1] .= B[2:end-1, 3:end] .- 2 * B[2:end-1, 2:end-1] .+ B[2:end-1, 1:end-2]

                            const ok = all(Array(A2) .== Array(A2_ref))
                        end
                        @test getfield(d2_memopt_kernel_ctx, :ok)
                    end;
                    @testset "@parallel_indices <kernel> (2D, memopt, optvars=A)" begin
                        A      = @zeros(nxy...)
                        B      = @zeros(nxy...)
                        A2     = @zeros(nxy...)
                        A2_ref = @zeros(nxy...)
                        copy!(A, [ix + (iy - 1) * size(A, 1) for ix=1:size(A, 1), iy=1:size(A, 2)].^3)
                        copy!(B, [2 * ix - iy for ix=1:size(B, 1), iy=1:size(B, 2)])
                        @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 optvars=A function mixed_memopt_indices!(A2, A, B)
                            if (1 < ix < size(A2, 1) && 1 < iy < size(A2, 2))
                                A2[ix, iy] = (A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]) + (B[ix + 1, iy] - 2 * B[ix, iy] + B[ix - 1, iy])
                            end
                            return
                        end
                        @parallel mixed_memopt_indices!(A2, A, B)
                        A2_ref[2:end-1, 2:end-1] .= (A[2:end-1, 3:end] .- 2 * A[2:end-1, 2:end-1] .+ A[2:end-1, 1:end-2]) .+ (B[3:end, 2:end-1] .- 2 * B[2:end-1, 2:end-1] .+ B[1:end-2, 2:end-1])
                        @test all(Array(A2) .== Array(A2_ref))
                    end;
                    @testset "@parallel_indices <kernel> (2D, memopt, optranges=(A=(0:0,-1:1,0:0),))" begin
                        A      = @zeros(nxy...)
                        A2     = @zeros(nxy...)
                        A2_ref = @zeros(nxy...)
                        copy!(A, [ix + (iy - 1) * size(A, 1) for ix=1:size(A, 1), iy=1:size(A, 2)].^3)
                        @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 optvars=A optranges=(A=(0:0, -1:1, 0:0),) function ranged_memopt_indices!(A2, A)
                            if (1 < iy < size(A2, 2))
                                A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                            end
                            return
                        end
                        @parallel ranged_memopt_indices!(A2, A)
                        A2_ref[:, 2:end-1] .= A[:, 3:end] .- 2 * A[:, 2:end-1] .+ A[:, 1:end-2]
                        @test all(Array(A2) .== Array(A2_ref))
                    end;
                    @testset "@parallel_indices <kernel> (2D, memopt, loopsize=4)" begin
                        A      = @zeros(nxy...)
                        A2     = @zeros(nxy...)
                        A2_ref = @zeros(nxy...)
                        copy!(A, [ix + (iy - 1) * size(A, 1) for ix=1:size(A, 1), iy=1:size(A, 2)].^3)
                        @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 loopsize=4 function loopsize_memopt_indices!(A2, A)
                            if (1 < iy < size(A2, 2))
                                A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                            end
                            return
                        end
                        @parallel loopsize_memopt_indices!(A2, A)
                        A2_ref[:, 2:end-1] .= A[:, 3:end] .- 2 * A[:, 2:end-1] .+ A[:, 1:end-2]
                        @test all(Array(A2) .== Array(A2_ref))
                    end;
                    @testset "@parallel_indices <kernel> (2D, memopt, optimize_halo_read=false)" begin
                        A      = @zeros(nxy...)
                        A2     = @zeros(nxy...)
                        A2_ref = @zeros(nxy...)
                        copy!(A, [ix + (iy - 1) * size(A, 1) for ix=1:size(A, 1), iy=1:size(A, 2)].^3)
                        @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 optvars=A optranges=(A=(0:0, -1:1, 0:0),) optimize_halo_read=false function halo_read_memopt_indices!(A2, A)
                            if (1 < iy < size(A2, 2))
                                A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                            end
                            return
                        end
                        @parallel halo_read_memopt_indices!(A2, A)
                        A2_ref[:, 2:end-1] .= A[:, 3:end] .- 2 * A[:, 2:end-1] .+ A[:, 1:end-2]
                        @test all(Array(A2) .== Array(A2_ref))
                    end;
            end;
            @reset_parallel_stencil()
        end;
        @testset "3. parallel <kernel> (with Fields)" begin
            @static if $package != $PKG_POLYESTER # TODO: this needs to be removed once Polyester supports padding
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 3, padding=true, nonconst_metadata=true)
                @require @is_initialized()
                @testset "padding" begin
                    @testset "@parallel <kernel> (3D, @all)" begin
                        A = @Field((4, 5, 6));
                        @parallel function write_indices!(A)
                            @all(A) = $ix + ($iy-1)*size(A,1) + ($iz-1)*size(A,1)*size(A,2); # NOTE: $ix, $iy, $iz come from ParallelStencil.INDICES.
                            return
                        end
                        @parallel write_indices!(A);
                        @test all(Array(A) .== [ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)])
                    end
                    @testset "@parallel <kernel> (3D, @inn)" begin
                        A = @Field((4, 5, 6));
                        @parallel function write_indices!(A)
                            @inn(A) = $ixi + ($iyi-1)*size(A,1) + ($izi-1)*size(A,1)*size(A,2); # NOTE: $ix, $iy, $iz come from ParallelStencil.INDICES.
                            return
                        end
                        @parallel write_indices!(A);
                        @test all(Array(A)[2:end-1,2:end-1,2:end-1] .== ([ix + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)])[2:end-1,2:end-1,2:end-1])
                    end
                    @testset "@parallel <kernel> (3D; on-the-fly)" begin
                        nxyz   = (32, 8, 8)
                        lam=dt=_dx=_dy=_dz = $FloatDefault(1)
                        T      = @Field(nxyz);
                        T2     = @Field(nxyz);
                        T2_ref = @Field(nxyz);
                        Ci     = @Field(nxyz, @ones);
                        copy!(T, [ix + (iy-1)*size(T,1) + (iz-1)*size(T,1)*size(T,2) for ix=1:size(T,1), iy=1:size(T,2), iz=1:size(T,3)].^3);
                        @parallel function diffusion3D_step!(T2, T, Ci, lam::Data.Number, dt::$FloatDefault, _dx, _dy, _dz)
                            @all(qx)   = -lam*@d_xi(T)*_dx                                          # Fourier's law of heat conduction
                            @all(qy)   = -lam*@d_yi(T)*_dy                                          # ...
                            @all(qz)   = -lam*@d_zi(T)*_dz                                          # ...
                            @all(dTdt) = @inn(Ci)*(-@d_xa(qx)*_dx - @d_ya(qy)*_dy - @d_za(qz)*_dz)  # Conservation of energy
                            @inn(T2)   = @inn(T) + dt*@all(dTdt)                                    # Update of temperature
                            return
                        end
                        @parallel diffusion3D_step!(T2, T, Ci, lam, dt, _dx, _dy, _dz);
                        T2_ref[2:end-1,2:end-1,2:end-1] .= T[2:end-1,2:end-1,2:end-1] .+ dt.*(lam.*Ci[2:end-1,2:end-1,2:end-1].*(
                                                ((T[3:end  ,2:end-1,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[1:end-2,2:end-1,2:end-1])).*_dx^2
                                                + ((T[2:end-1,3:end  ,2:end-1] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,1:end-2,2:end-1])).*_dy^2
                                                + ((T[2:end-1,2:end-1,3:end  ] .- T[2:end-1,2:end-1,2:end-1]) .- (T[2:end-1,2:end-1,2:end-1] .- T[2:end-1,2:end-1,1:end-2])).*_dz^2)
                                                );
                        @test all(Array(T2) .== Array(T2_ref))
                    end
                end;
                @reset_parallel_stencil()
            end
        end;
        @testset "4. global defaults" begin
            @testset "inbounds=true" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 1, inbounds=true, nonconst_metadata=true)
                @require @is_initialized
                expansion = @prettystring(1, @parallel_indices (ix) inbounds=true f(A) = (2*A; return))
                @test occursin("Base.@inbounds begin", expansion)
                expansion = @prettystring(1, @parallel_indices (ix) f(A) = (2*A; return))
                @test occursin("Base.@inbounds begin", expansion)
                expansion = @prettystring(1, @parallel_indices (ix) inbounds=false f(A) = (2*A; return))
                @test !occursin("Base.@inbounds begin", expansion)
                @reset_parallel_stencil()
            end;
            @testset "padding=true" begin
                @static if $package != $PKG_POLYESTER # TODO: this needs to be removed once Polyester supports padding
                    @require !@is_initialized()
                    @init_parallel_stencil($package, $FloatDefault, 3, padding=true, nonconst_metadata=true)
                    @require @is_initialized
                    @testset "apply masks | handling padding (padding=true (globally))" begin
                        # Needles generated like in the corresponding testset above (prettystring *function*; ix/iy/iz spliced
                        # for @inn too, since with padding=true the *in* indices are substituted by the plain indices).
                        mask_all_true = prettystring(:((A.indices[1])[1] <= $ix <= (A.indices[1])[end] && ((A.indices[2])[1] <= $iy <= (A.indices[2])[end] && (A.indices[3])[1] <= $iz <= (A.indices[3])[end])))
                        expansion = @prettystring(1, @parallel sum!(A, B) = (@all(A) = @all(A) + @all(B); return))
                        @test occursin("if $mask_all_true", expansion)
                        mask_inn_true = prettystring(:((A.indices[1])[1] < $ix < (A.indices[1])[end] && ((A.indices[2])[1] < $iy < (A.indices[2])[end] && (A.indices[3])[1] < $iz < (A.indices[3])[end])))
                        expansion = @prettystring(1, @parallel sum!(A, B) = (@inn(A) = @inn(A) + @inn(B); return))
                        @test occursin("if $mask_inn_true", expansion)
                        @test occursin("A.parent[$ix_s, $iy_s, $iz_s] = A.parent[$ix_s, $iy_s, $iz_s] + B.parent[$ix_s, $iy_s, $iz_s]", expansion)
                    end;
                    @testset "apply masks | handling padding (padding=false)" begin
                        expansion = @prettystring(1, @parallel padding=false sum!(A, B) = (@all(A) = @all(A) + @all(B); return))
                        @test occursin("if $ix_s <= size(A, 1) && ($iy_s <= size(A, 2) && $iz_s <= size(A, 3))", expansion)
                        expansion = @prettystring(1, @parallel padding=false sum!(A, B) = (@inn(A) = @inn(A) + @inn(B); return))
                        @test occursin("if $ix_s < size(A, 1) - 1 && ($iy_s < size(A, 2) - 1 && $iz_s < size(A, 3) - 1)", expansion)
                        @test occursin("A[$ix_s + 1, $iy_s + 1, $iz_s + 1] = A[$ix_s + 1, $iy_s + 1, $iz_s + 1] + B[$ix_s + 1, $iy_s + 1, $iz_s + 1]", expansion)
                    end;
                    @reset_parallel_stencil()
                end
            end;
            @testset "@parallel_indices (I...) (1D)" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 1, nonconst_metadata=true)
                @require @is_initialized
                A  = @zeros(4*5*6)
                scale = $FloatDefault(1)
                @parallel_indices (I...) function write_indices!(A, scale) # NOTE: the argument must not be named like a global constant (e.g. `one`): Polyester's @batch would capture it instead of passing it as argument, which is not supported on aarch64.
                    A[I...] = sum((I .- (1,)) .* (scale));
                    return
                end
                @parallel write_indices!(A, scale);
                @test all(Array(A) .== [(ix-1) for ix=1:size(A,1)])
                @reset_parallel_stencil()
            end;
            @testset "@parallel_indices (I...) (2D)" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 2, nonconst_metadata=true)
                @require @is_initialized
                A  = @zeros(4, 5*6)
                scale = $FloatDefault(1)
                @parallel_indices (I...) function write_indices!(A, scale)
                    A[I...] = sum((I .- (1,)) .* (scale, size(A,1)));
                    return
                end
                @parallel write_indices!(A, scale);
                @test all(Array(A) .== [(ix-1) + (iy-1)*size(A,1) for ix=1:size(A,1), iy=1:size(A,2)])
                @reset_parallel_stencil()
            end;
            @testset "@parallel_indices (I...) (3D)" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 3, nonconst_metadata=true)
                @require @is_initialized
                A  = @zeros(4, 5, 6)
                scale = $FloatDefault(1)
                @parallel_indices (I...) function write_indices!(A, scale)
                    A[I...] = sum((I .- (1,)) .* (scale, size(A,1), size(A,1)*size(A,2)));
                    return
                end
                @parallel write_indices!(A, scale);
                @test all(Array(A) .== [(ix-1) + (iy-1)*size(A,1) + (iz-1)*size(A,1)*size(A,2) for ix=1:size(A,1), iy=1:size(A,2), iz=1:size(A,3)])
                @reset_parallel_stencil()
            end;
            @testset "double_buffering_opt global default" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 3, nonconst_metadata=true)
                @require @is_initialized

                @parallel function opt_default!(A, B)
                    @all(A) = @all(B)
                    return
                end
                A_d = @zeros(4, 5, 6)
                B_d = @ones(4, 5, 6)
                md = @metadata opt_default!(A_d, B_d)
                @test md.double_buffering_opt == true

                @reset_parallel_stencil()
            end;
            @testset "double_buffering_opt=false global" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 3, double_buffering_opt=false, nonconst_metadata=true)
                @require @is_initialized

                @parallel function opt_false!(A, B)
                    @all(A) = @all(B)
                    return
                end
                A_f = @zeros(4, 5, 6)
                B_f = @ones(4, 5, 6)
                md = @metadata opt_false!(A_f, B_f)
                @test md.double_buffering_opt == false

                @reset_parallel_stencil()
            end;
            @testset "double_buffering_opt per-kernel override" begin
                @require !@is_initialized()
                @init_parallel_stencil($package, $FloatDefault, 3, double_buffering_opt=false, nonconst_metadata=true)
                @require @is_initialized

                @parallel double_buffering_opt=true function opt_override!(A, B)
                    @all(A) = @all(B)
                    return
                end
                A_o = @zeros(4, 5, 6)
                B_o = @ones(4, 5, 6)
                md = @metadata opt_override!(A_o, B_o)
                @test md.double_buffering_opt == true

                @reset_parallel_stencil()
            end;
        end;
        @testset "5. parallel macros (numbertype and ndims omitted)" begin
            @require !@is_initialized()
            @init_parallel_stencil(package = $package, nonconst_metadata=true)
            @require @is_initialized
            $(interpolate(:__T__, ARRAYTYPES, :(
                @testset "Data.__T__{T} to Data.Device.__T__{T}" begin
                    @static if @isgpu($package)
                        expansion = @prettystring(1, @parallel ndims=3 double_buffering_opt=false f(A::Data.__T__{T}, B::Data.__T__{T}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Device.__T__{T}, B::Data.Device.__T__{T},", expansion)
                    end
                end;
            )))
            $(interpolate(:__T__, FIELDTYPES, :(
                @testset "Data.Fields.__T__{T} to Data.Fields.Device.__T__{T}" begin
                    @static if @isgpu($package)
                        expansion = @prettystring(1, @parallel ndims=3 double_buffering_opt=false f(A::Data.Fields.__T__{T}, B::Data.Fields.__T__{T}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Fields.Device.__T__{T}, B::Data.Fields.Device.__T__{T},", expansion)
                    end
                end;
            )))
            @testset "N substitution | ndims tuple expansion" begin
                @testset "@parallel" begin
                    @testset "N substitution (ndims=2, N=3)" begin
                        expansion = @prettystring(1, @parallel ndims=2 N=3 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{T, 3}, B::Data.Array{T, 3},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=2)" begin
                        expansion = @prettystring(1, @parallel ndims=2 N=2 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=1)" begin
                        expansion = @prettystring(1, @parallel ndims=2 N=1 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{T, 1}, B::Data.Array{T, 1},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=ndims)" begin
                        expansion = @prettystring(1, @parallel ndims=2 N=ndims f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=ndims+2)" begin
                        expansion = @prettystring(1, @parallel ndims=2 N=ndims+2 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("f(A::Data.Array{T, 4}, B::Data.Array{T, 4},", expansion)
                    end;
                    @testset "ndims tuple expansion (ndims=(1,2,3), N=ndims)" begin
                        expansion = @prettystring(2, @parallel ndims=(1,2,3) N=ndims f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("@parallel ndims = 1 function f(A::Data.Array{T, 1}, B::Data.Array{T, 1},", expansion)
                        @test occursin("@parallel ndims = 2 function f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                        @test occursin("@parallel ndims = 3 function f(A::Data.Array{T, 3}, B::Data.Array{T, 3},", expansion)
                    end;
                    @testset "ndims tuple expansion (ndims=(1,3), N=ndims.+1)" begin
                        expansion = @prettystring(2, @parallel ndims=(1,3) N=ndims.+1 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (@all(A) = @all(B)^c; return))
                        @test occursin("@parallel ndims = 1 function f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                        @test occursin("@parallel ndims = 3 function f(A::Data.Array{T, 4}, B::Data.Array{T, 4},", expansion)
                        @test !occursin("@parallel ndims = 2", expansion)
                    end;
                end;
                @testset "@parallel_indices" begin
                    @testset "N substitution (ndims=2, N=3)" begin
                        expansion = @prettystring(1, @parallel_indices I... ndims=2 N=3 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("f(A::Data.Array{T, 3}, B::Data.Array{T, 3},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=2)" begin
                        expansion = @prettystring(1, @parallel_indices I... ndims=2 N=2 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=1)" begin
                        expansion = @prettystring(1, @parallel_indices I... ndims=2 N=1 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("f(A::Data.Array{T, 1}, B::Data.Array{T, 1},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=ndims)" begin
                        expansion = @prettystring(1, @parallel_indices I... ndims=2 N=ndims f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                    end;
                    @testset "N substitution (ndims=2, N=ndims+2)" begin
                        expansion = @prettystring(1, @parallel_indices I... ndims=2 N=ndims+2 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("f(A::Data.Array{T, 4}, B::Data.Array{T, 4},", expansion)
                    end;
                    @testset "ndims tuple expansion (ndims=(1,2,3), N=ndims)" begin
                        expansion = @prettystring(2, @parallel_indices I... ndims=(1,2,3) N=ndims f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("@parallel_indices I... ndims = 1 function f(A::Data.Array{T, 1}, B::Data.Array{T, 1},", expansion)
                        @test occursin("@parallel_indices I... ndims = 2 function f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                        @test occursin("@parallel_indices I... ndims = 3 function f(A::Data.Array{T, 3}, B::Data.Array{T, 3},", expansion)
                    end;
                    @testset "ndims tuple expansion (ndims=(1,3), N=ndims.+1)" begin
                        expansion = @prettystring(2, @parallel_indices I... ndims=(1,3) N=ndims.+1 f(A::Data.Array{T,N}, B::Data.Array{T,N}, c::Integer) where T <: PSNumber = (A[I...] = B[I...]^c; return))
                        @test occursin("@parallel_indices I... ndims = 1 function f(A::Data.Array{T, 2}, B::Data.Array{T, 2},", expansion)
                        @test occursin("@parallel_indices I... ndims = 3 function f(A::Data.Array{T, 4}, B::Data.Array{T, 4},", expansion)
                        @test !occursin("@parallel_indices I... ndims = 2", expansion)
                    end;
                end;
            end;
            @reset_parallel_stencil()
        end;
        @testset "6. metadata" begin
            @require !@is_initialized()
            @init_parallel_stencil($package, $FloatDefault, 3, nonconst_metadata=true)
            @require @is_initialized()
            @testset "standard" begin
                @parallel_indices (ix, iy, iz) function metadata_probe!(A, B, D)
                    A[ix, iy, iz] = 2.0 * B[ix, iy, iz]
                    return
                end
                A = @zeros(4, 5, 6)
                B = @ones(4, 5, 6)
                D = @ones(4, 5, 6, 2)
                @test hasmethod(metadata_probe!, Tuple{ParallelStencil.KernelMetadata, typeof(A), typeof(B), typeof(D)})
                metadata = @metadata metadata_probe!(A, B, D)
                metadata_symbols = sort(setdiff(names(metadata; all=true), names(metadata)))
                @test metadata isa Module
                @test length(names(metadata)) == 1
                @test metadata_symbols == [:memopt, :nb_parallel_indices]
                @test metadata.memopt == false
                @test metadata.nb_parallel_indices == 3
                @test all(Array(A) .== 0)
            end;
            @testset "kernel not called by its name (issue #234)" begin
                @parallel_indices (ix, iy, iz) function metadata_indirect_probe!(A, B)
                    A[ix, iy, iz] = 2.0 * B[ix, iy, iz]
                    return
                end
                A = @zeros(4, 5, 6)
                B = @ones(4, 5, 6)
                s = (kernel=metadata_indirect_probe!, A=A, B=B)
                launch!(kernel, A, B) = @parallel kernel(A, B)
                @test (@metadata s.kernel(A, B)).nb_parallel_indices == 3
                @parallel s.kernel(s.A, s.B)
                @test all(Array(A) .== 2.0)
                A .= 0
                launch!(metadata_indirect_probe!, A, B)
                @test all(Array(A) .== 2.0)
            end;
            @static if $package != $PKG_KERNELABSTRACTIONS
                @testset "memopt" begin
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 optvars=B optranges=(B=(0:0,0:0,0:0),) function metadata_memopt_probe!(A, B, D)
                        A[ix, iy, iz] = 2.0 * B[ix, iy, iz]
                        return
                    end
                    A = @zeros(4, 5, 6)
                    B = @ones(4, 5, 6)
                    D = @ones(4, 5, 6, 2)
                    @test hasmethod(metadata_memopt_probe!, Tuple{ParallelStencil.KernelMetadata, typeof(A), typeof(B), typeof(D)})
                    metadata = @metadata metadata_memopt_probe!(A, B, D)
                    metadata_symbols = sort(setdiff(names(metadata; all=true), names(metadata)))
                    @test metadata isa Module
                    @test length(names(metadata)) == 1
                    @test metadata_symbols == [:explicit_optranges_drop_by_count_syms, :explicit_optranges_drop_front_syms, :explicit_optranges_length_syms, :is_parallel_kernel, :loopdim, :loopsize, :loopsizes, :memopt, :nb_parallel_indices, :nonconst_metadata, :offset_maxs, :offset_mins, :offsets, :optranges, :optranges_drop_by_access_count, :optranges_drop_front, :optranges_length, :optranges_z, :optvars, :reindexing, :shmem_dim1, :shmem_dim2, :shmem_optvars, :shmem_spans, :stencilranges, :use_any_shmem, :use_shmemhalos, :useprivate]
                    @test metadata.is_parallel_kernel == false
                    @test metadata.loopdim == 3
                    @test metadata.loopsize == 3
                    @test metadata.loopsizes == (1, 1, 3)
                    @test metadata.memopt == true
                    @test metadata.nb_parallel_indices == 3
                    @test metadata.nonconst_metadata == true
                    @test metadata.offsets[:B][(0, 0)][0] == 1
                    @test metadata.optranges[:B] == (0:0, 0:0, 0:0)
                    @test metadata.optvars == (:B,)
                    @test metadata.shmem_dim1 == 1
                    @test metadata.shmem_dim2 == 2
                    @test metadata.shmem_optvars == ()
                    @test metadata.shmem_optvars isa NTuple{0,Symbol}
                    @test metadata.shmem_spans == (B = (0, 0),)
                    @test metadata.stencilranges == (B = (0:0, 0:0, 0:0),)
                    @test metadata.use_any_shmem == false
                    @test metadata.use_shmemhalos[:B] == true
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 optvars=B optranges=(B=(0:0,0:0,-1:1),) function metadata_memopt_zstencil_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix, iy, iz-1] + B[ix, iy, iz] + B[ix, iy, iz+1] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_z = @metadata metadata_memopt_zstencil_probe!(A, B, D)
                    @test metadata_z.shmem_optvars == ()
                    @test metadata_z.shmem_optvars isa NTuple{0,Symbol}
                    @test metadata_z.shmem_spans == (B = (0, 0),)
                    @test metadata_z.stencilranges == (B = (0:0, 0:0, -1:1),)
                    @test metadata_z.use_any_shmem == false
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 optvars=B function metadata_memopt_fullstencil_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix,iy,iz-1] + B[ix,iy,iz] + B[ix,iy,iz+1] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_full = @metadata metadata_memopt_fullstencil_probe!(A, B, D)
                    # All read-only accesses of `B` sit at the single (Δx,Δy)=(0,0) cell with z-offsets {-1,0,1} (one contiguous 3-cell cluster). x/y collapse to the `(0,0)` point range; the auto path keeps the whole `[-1:1]` z-stencil when `optranges_length[B]=Inf` (pre-v"8" CUDA), and the highest two consecutive z-offsets → `0:1` otherwise (`optranges_length[B]=2` and `optranges_drop_front[B]=false` (default) for CUDA >= v"8" and all non-CUDA, which report `v"∞"`). Either way there is no x/y halo here, so no shared memory is allocated. The branch keys off `optranges_length` (in the metadata) rather than `get_compute_capability($package)`, because `$package` is interpolated as a `Module` (not a `Symbol`) inside this `eval(:(` block.
                    if metadata_full.optranges_length[:B] === Inf
                        @test metadata_full.shmem_optvars == ()
                        @test metadata_full.shmem_optvars isa NTuple{0,Symbol}
                        @test metadata_full.shmem_spans == (B = (0, 0),)
                        @test metadata_full.stencilranges == (B = (0:0, 0:0, -1:1),)
                        @test metadata_full.use_any_shmem == false
                    else
                        @test metadata_full.shmem_optvars == ()
                        @test metadata_full.shmem_optvars isa NTuple{0,Symbol}
                        @test metadata_full.shmem_spans == (B = (0, 0),)
                        @test metadata_full.stencilranges == (B = (0:0, 0:0, 0:1),)
                        @test metadata_full.use_any_shmem == false
                        @test metadata_full.optranges_length == (B = 2,)
                    end
                    @parallel_indices (ix, iy) ndims=2 memopt=true loopdim=2 loopsize=5 optvars=B optranges=(B=(0:0,-1:1,0:0),) function metadata_memopt_2d_probe!(A, B)
                        if (1 < iy < size(A, 2))
                            A[ix, iy] = B[ix, iy - 1] + B[ix, iy] + B[ix, iy + 1]
                        end
                        return
                    end
                    A2 = @zeros(4, 5)
                    B2 = @ones(4, 5)
                    metadata_2d = @metadata metadata_memopt_2d_probe!(A2, B2)
                    @test metadata_2d.nb_parallel_indices == 2
                    @test metadata_2d.loopdim == 2
                    @test metadata_2d.loopsize == 5
                    @test metadata_2d.loopsizes == (1, 5, 1)
                    @test metadata_2d.memopt == true
                    @test metadata_2d.optranges[:B] == (0:0, -1:1, 0:0)
                    @test metadata_2d.optvars == (:B,)
                    @test metadata_2d.shmem_dim1 == 1
                    @test metadata_2d.shmem_dim2 == 3
                    @test metadata_2d.shmem_optvars == ()
                    @test metadata_2d.shmem_optvars isa NTuple{0,Symbol}
                    @test metadata_2d.shmem_spans == (B = (0, 0),)
                    @test metadata_2d.stencilranges == (B = (0:0, -1:1, 0:0),)
                    @test metadata_2d.use_any_shmem == false
                    @test metadata_2d.use_shmemhalos[:B] == false
                    @test ParallelStencil.compute_memopt_shmem(Val(metadata_2d.shmem_optvars), Val(metadata_2d.use_shmemhalos), Val(metadata_2d.shmem_spans), Val(metadata_2d.shmem_dim1), Val(metadata_2d.shmem_dim2), (8, 4, 1), $FloatDefault) == 0
                    @test all(Array(A) .== 0)
                    @test metadata.useprivate == false
                    @test metadata_z.useprivate == false
                    @test metadata_full.useprivate == false
                    @parallel_indices (ix, iy, iz) memopt=true useprivate=true loopsize=3 optvars=B optranges=(B=(0:0,0:0,-1:1),) function metadata_memopt_useprivate_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix, iy, iz-1] + B[ix, iy, iz] + B[ix, iy, iz+1] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_useprivate = @metadata metadata_memopt_useprivate_probe!(A, B, D)
                    @test metadata_useprivate.useprivate == true
                    @parallel_indices (ix, iy, iz) memopt=true useprivate=true loopsize=3 function metadata_memopt_useprivate_auto_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix, iy, iz-1] + B[ix, iy, iz] + B[ix, iy, iz+1] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_useprivate_auto = @metadata metadata_memopt_useprivate_auto_probe!(A, B, D)
                    @test metadata_useprivate_auto.useprivate == true
                    @test metadata_useprivate_auto.optvars == metadata_full.optvars
                    @test metadata_useprivate_auto.stencilranges == metadata_full.stencilranges
                    @test metadata_useprivate_auto.offsets == metadata_full.offsets
                    @parallel_indices (ix, iy, iz) memopt=true useprivate=true loopsize=3 optvars=() function metadata_memopt_useprivate_zloop_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix, iy, iz-1] + B[ix, iy, iz] + B[ix, iy, iz+1] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_useprivate_zloop = @metadata metadata_memopt_useprivate_zloop_probe!(A, B, D)
                    @test metadata_useprivate_zloop.useprivate == true
                    @test metadata_useprivate_zloop.optvars == ()
                    @parallel_indices (ix, iy, iz) memopt=true useprivate=true loopsize=3 optranges_length=(B=2,) function metadata_memopt_useprivate_window_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix, iy, iz-1] + B[ix, iy, iz] + B[ix, iy, iz+1] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_useprivate_window = @metadata metadata_memopt_useprivate_window_probe!(A, B, D)
                    @test metadata_useprivate_window.useprivate == true
                    @test metadata_useprivate_window.optranges_length == (B = 2,)
                    @parallel_indices (ix, iy, iz) memopt=true useprivate=true loopsize=3 optvars=B optranges=(B=(-1:1,0:0,-1:1),) function metadata_memopt_useprivate_shmem_probe!(A, B, D)
                        A[ix, iy, iz] = B[ix-1,iy,iz] + B[ix,iy,iz-1] + B[ix,iy,iz] + B[ix,iy,iz+1] + B[ix+1,iy,iz] + D[ix, iy, iz, 1]
                        return
                    end
                    metadata_useprivate_shmem = @metadata metadata_memopt_useprivate_shmem_probe!(A, B, D)
                    @test metadata_useprivate_shmem.useprivate == true
                    @test metadata_useprivate_shmem.shmem_optvars == (:B,)
                    @test metadata_useprivate_shmem.use_any_shmem == true
                    @parallel_indices (ix, iy) ndims=2 memopt=true useprivate=true loopdim=2 loopsize=5 optvars=B optranges=(B=(0:0,-1:1,0:0),) function metadata_memopt_useprivate_2d_probe!(A, B)
                        if (1 < iy < size(A, 2))
                            A[ix, iy] = B[ix, iy - 1] + B[ix, iy] + B[ix, iy + 1]
                        end
                        return
                    end
                    metadata_useprivate_2d = @metadata metadata_memopt_useprivate_2d_probe!(A2, B2)
                    @test metadata_useprivate_2d.useprivate == true
                    @test metadata_useprivate_2d.stencilranges == metadata_2d.stencilranges
                    @test metadata_2d.useprivate == false
                end;
                # The test checks that without `optvars=` no `MethodError: no method matching define_shmem_exprs(::Dict{Any, Any}, ::Int64)` is raised at declaration time.
                @parallel_indices (ix, iy, iz) memopt=true loopsize=3 function _mixed_optvars_no_shmem_bug_probe!(A, BV, B)
                    A[ix, iy, iz] = BV.z[ix,iy,iz-1] + BV.z[ix,iy,iz] + BV.z[ix,iy,iz+1] + B[ix,iy,iz-1] + B[ix,iy,iz] + B[ix,iy,iz+1]
                    return
                end;
                @test true  # reaching here means the @parallel_indices declaration did not raise (no MethodError).
            end;
            @reset_parallel_stencil()
        end;
        @testset "7. Exceptions" begin
            @init_parallel_stencil($package, $FloatDefault, 3, nonconst_metadata=true)
            @require @is_initialized
            @testset "arguments @parallel" begin
                @test_throws ArgumentError checkargs_parallel();                                                  # Error: isempty(args)
                @test_throws ArgumentError checkargs_parallel(:(f()), :(something));                              # Error: last arg is not function or a kernel call.
                @test_throws ArgumentError checkargs_parallel(:(f()=99), :(something));                           # Error: last arg is not function or a kernel call.
                @test_throws ArgumentError checkargs_parallel(:(f(;s=1)));                                        # Error: function call with keyword argument.
                @test_throws ArgumentError checkargs_parallel(:(f(;s=1)=(99*s; return)))                          # Error: function definition with keyword argument.
                @test_throws ArgumentError checkargs_parallel(:(something), :(f()=99));                           # Error: if last arg is a function, then there cannot be any other argument.
                @test_throws ArgumentError checkargs_parallel(:ranges, :nblocks, :nthreads, :something, :(f()));  # Error: if last arg is a kernel call, then we have an error if length(posargs) > 3
                @test_throws ArgumentError validate_body(:(a = b + 1))
                @test_throws ArgumentError validate_body(:(a = b + 1; @all(A) = @all(B) + 1))
                @test_throws ArgumentError validate_body(:(A = @all(B) + 1; @all(A) = @all(B) + 1))
            end;
            @testset "automatic ranges: error if not all parallel indices are used" begin
                @test_throws ArgumentError parallel_indices(:((ix, iy, iz)),
                :(function write_xy_plane!(A)
                    A[ix, iy, 1] = 2.0 * A[ix, iy, 1]
                    return
                end))
                @test_throws ArgumentError parallel_indices(:((ix, iy)),
                :(function write_y_line!(A)
                    A[1, iy] = 2.0 * A[1, iy]
                    return
                end))
            end;
            @testset "automatic ranges: error if input array has more dimensions than parallel indices" begin
                @parallel_indices (ix, iy) function write_xy_plane!(A)
                    A[ix, iy, 1] = 2.0 * A[ix, iy, 1]
                    A[ix, iy, 2] = 2.0 * A[ix, iy, 2]
                    return
                end
                @parallel_indices (ix) function write_x_line!(A)
                    A[ix, 1] = 2.0 * A[ix, 1]
                    A[ix, 2] = 2.0 * A[ix, 2]
                    return
                end
                A3 = @ones(4, 5, 2)
                A2 = @ones(4, 2)
                @test_throws ArgumentError @parallel write_xy_plane!(A3)
                @test_throws ArgumentError @parallel write_x_line!(A2)
                @parallel (1:size(A3,1), 1:size(A3,2)) write_xy_plane!(A3)
                @parallel (1:size(A2,1)) write_x_line!(A2)
                @test A3 == $FloatDefault(2) .* @ones(4, 5, 2)
                @test A2 == $FloatDefault(2) .* @ones(4, 2)
            end;
            @testset "automatic ranges (memopt): error if not all parallel indices are used" begin
                @test_throws ArgumentError parallel_indices(:((ix, iy, iz)), :(memopt=true),
                :(function write_xy_plane!(A, B)
                    A[ix, iy, 1] = 2.0 * A[ix, iy, 1] + B[ix, iy, 1]
                    return
                end))
                @test_throws ArgumentError parallel_indices(:((ix, iy)), :(memopt=true),
                :(function write_y_line!(A, B)
                    A[1, iy] = 2.0 * A[1, iy] + B[1, iy]
                    return
                end))
            end;
            @static if $package != $PKG_KERNELABSTRACTIONS
                @testset "automatic ranges (memopt): error if input array has more dimensions than parallel indices" begin
                    @parallel_indices (ix, iy, iz) memopt=true loopsize=3 optvars=B optranges=(B=(0:0,0:0,0:0),) function write_xy_plane!(A, B, D)
                        A[ix, iy, iz] = 2.0 * B[ix, iy, iz]
                        return
                    end
                    A3 = @zeros(4, 5, 6)
                    B3 = @ones(4, 5, 6)
                    D4 = @ones(4, 5, 6, 2)
                    @test_throws ArgumentError @parallel memopt=true write_xy_plane!(A3, B3, D4)
                    @static if $package in [$PKG_CUDA, $PKG_AMDGPU]
                        @parallel (1:size(A3,1), 1:size(A3,2), 1:size(A3,3)) memopt=true write_xy_plane!(A3, B3, D4)
                        @test A3 == 2.0 .* @ones(4, 5, 6)
                    end
                end;
                @testset "declaration (memopt): error if 2-D kernels use shared-memory keywords or unsupported dimensionalities" begin
                    @test_throws ArgumentError parallel_indices(:((ix, iy)), :(ndims=2), :(memopt=true), :(loopdim=2), :(useshmemhalos=(A=true,)),
                    :(function invalid_2d_memopt_indices!(A2, A)
                        if (1 < iy < size(A2, 2))
                            A2[ix, iy] = A[ix, iy + 1] - 2 * A[ix, iy] + A[ix, iy - 1]
                        end
                        return
                    end))
                    @test_throws ArgumentError parallel(LineNumberNode(@__LINE__, Symbol(@__FILE__)), @__MODULE__, :(ndims=2), :(memopt=true), :(optvars=B), :(loopdim=2), :(useshmemhalos=(B=true,)),
                    :(function invalid_2d_memopt_kernel!(A2, B)
                        @inn(A2) = FiniteDifferences2D.@d2_yi(B)
                        return
                    end))
                    @test_throws ArgumentError parallel_indices(:((ix, iy, iz, iw)), :(memopt=true), :(loopdim=4),
                    :(function invalid_4d_memopt_indices!(A2, A)
                        A2[ix, iy, iz, iw] = A[ix, iy, iz, iw]
                        return
                    end))
                end;
            end;
            @reset_parallel_stencil()
        end;
    end;
)) end;

end

# Optional single-init-once / no-reset "xPU" second block (requires runtime-reachable Data/TData submodules). The macro-expansion + runtime-launch halves of the Field type use verification cannot be exercised in the dominant reset-driven loop on GPU backends after the first `@reset_parallel_stencil`, so they are merged here. Each runtime launch follows the established `@parallel_indices (1D/2D/3D) → @parallel <kernel>; @test all(Array(...) .== ...)` idiom; VectorField/BVectorField use the shared single parameter (components == per-component dim) and TensorField uses separate parameters (components = N*(N+1)/2 vs per-component dim = N).
PKG_FOR_XPU_TESTS = (PKG_CUDA in TEST_PACKAGES) ? [PKG_CUDA] : (PKG_AMDGPU in TEST_PACKAGES) ? [PKG_AMDGPU] : (PKG_METAL in TEST_PACKAGES) ? [PKG_METAL] : (PKG_THREADS in TEST_PACKAGES) ? [PKG_THREADS] : []
@static for package in PKG_FOR_XPU_TESTS
    FloatDefault = (package == PKG_METAL) ? Float32 : Float64 # Metal does not support Float64

eval(:(
    @testset "$(basename(@__FILE__)) (package: $(nameof($package)) - xPU)" begin
        @require !@is_initialized()
        @init_parallel_stencil($package, $FloatDefault, 3, padding=true) #NOTE: padding=true is intentionally set here to test this code path, whereas in ParallelKernel/test_parallel.jl it is set to false to test that code path (we can test only one path per file... - so this is a pragmatic choice). It must by no means be changed to padding=false here!
        @require @is_initialized()
        using .Data.Fields
        (nx, ny, nz) = (3, 4, 5)
        # Helper: move a CPU-initialized padded aggregate field (NamedTuple of SubArrays of CPU arrays) to the active backend by pushing each component's parent through Data.Array and rebuilding the same SubArray view, so the source is GPU-compatible without device scalar indexing.
        function to_device_field(F)
            NamedTuple{keys(F)}(map(values(F)) do comp
                parent_dev = Data.Array(Array(comp.parent))
                Base.SubArray(parent_dev, comp.indices)
            end)
        end
        # Runtime-launch half of the scalar `Field` macro-expansion sub-testsets above (dispatch of the converted device signature cannot be established by macro expansion alone). Each kernel uses `@all(A) = @all(B); return`, so the same body serves with padding enabled or disabled (`@within` bounds each per-component write against its own bounds). The second block sets `ndims=3` globally (only FiniteDifferences3D is loaded here; 1-D/2-D variants are therefore not present in this block), and each kernel is launched at runtime on the default CPU host code path with a field allocated by `@Field`.
        @testset "Fields.Field to Data.Fields.Device.Field" begin
            @parallel function copy_field_3D!(A::Fields.Field, B::Fields.Field)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @Field((nx, ny, nz))
            F_B_3D = @Field((nx, ny, nz)); fill!(F_B_3D, 3.0)
            @parallel copy_field_3D!(F_A_3D, F_B_3D)
            @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "Field to Data.Fields.Device.Field" begin
            @parallel function copy_field_3D!(A::Field, B::Field)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @Field((nx, ny, nz))
            F_B_3D = @Field((nx, ny, nz)); fill!(F_B_3D, 3.0)
            @parallel copy_field_3D!(F_A_3D, F_B_3D)
            @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        # Analogous runtime-launch sub-testsets for the remaining component-field FIELDTYPES kinds (3-D variants only, for the reason given above the scalar `Field` sub-testset). Each uses the `@all(A) = @all(B); return` body that serves with padding enabled or disabled.
        @testset "XField to Data.Fields.Device.XField" begin
            @parallel function copy_field_3D!(A::XField, B::XField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @XField((nx, ny, nz)); F_B_3D = @XField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "YField to Data.Fields.Device.YField" begin
            @parallel function copy_field_3D!(A::YField, B::YField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @YField((nx, ny, nz)); F_B_3D = @YField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "ZField to Data.Fields.Device.ZField" begin
            @parallel function copy_field_3D!(A::ZField, B::ZField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @ZField((nx, ny, nz)); F_B_3D = @ZField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "BXField to Data.Fields.Device.BXField" begin
            @parallel function copy_field_3D!(A::BXField, B::BXField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @BXField((nx, ny, nz)); F_B_3D = @BXField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "BYField to Data.Fields.Device.BYField" begin
            @parallel function copy_field_3D!(A::BYField, B::BYField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @BYField((nx, ny, nz)); F_B_3D = @BYField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "BZField to Data.Fields.Device.BZField" begin
            @parallel function copy_field_3D!(A::BZField, B::BZField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @BZField((nx, ny, nz)); F_B_3D = @BZField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "XXField to Data.Fields.Device.XXField" begin
            @parallel function copy_field_3D!(A::XXField, B::XXField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @XXField((nx, ny, nz)); F_B_3D = @XXField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "YYField to Data.Fields.Device.YYField" begin
            @parallel function copy_field_3D!(A::YYField, B::YYField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @YYField((nx, ny, nz)); F_B_3D = @YYField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "ZZField to Data.Fields.Device.ZZField" begin
            @parallel function copy_field_3D!(A::ZZField, B::ZZField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @ZZField((nx, ny, nz)); F_B_3D = @ZZField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "XYField to Data.Fields.Device.XYField" begin
            @parallel function copy_field_3D!(A::XYField, B::XYField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @XYField((nx, ny, nz)); F_B_3D = @XYField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "XZField to Data.Fields.Device.XZField" begin
            @parallel function copy_field_3D!(A::XZField, B::XZField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @XZField((nx, ny, nz)); F_B_3D = @XZField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "YZField to Data.Fields.Device.YZField" begin
            @parallel function copy_field_3D!(A::YZField, B::YZField)
                @all(A) = @all(B)
                return
            end
            F_A_3D = @YZField((nx, ny, nz)); F_B_3D = @YZField((nx, ny, nz)); fill!(F_B_3D, 3.0); @parallel copy_field_3D!(F_A_3D, F_B_3D); @test all(Array(F_A_3D) .== Array(F_B_3D))
        end;
        @testset "VectorField to Data.Fields.Device.VectorField" begin
            # VectorField: component count == per-component dim (single shared alias parameter). `@all(V.<comp>)` is bounded by `@within("@all", V.<comp>)` against each component's own bounds, so the same body serves with padding enabled or disabled. A CPU mirror is built from the backend template, filled with the canonical index pattern via host scalar loops, and moved to the backend with `to_device_field`; each `ref_*` is computed from the component's own `size(...)`.
            @parallel function copy_vectorfield!(A::VectorField, B::VectorField)
                @all(A.x) = @all(B.x)
                @all(A.y) = @all(B.y)
                @all(A.z) = @all(B.z)
                return
            end
            V_B_tmpl = @VectorField((nx, ny, nz))
            V_B_cpu  = NamedTuple{keys(V_B_tmpl)}(map(values(V_B_tmpl)) do comp
                parent_cpu = Array{$FloatDefault}(undef, size(comp.parent))
                Base.SubArray(parent_cpu, comp.indices)
            end)
            for ci in (:x, :y, :z)
                for iz in 1:size(getfield(V_B_cpu, ci), 3), iy in 1:size(getfield(V_B_cpu, ci), 2), ix in 1:size(getfield(V_B_cpu, ci), 1)
                    getfield(V_B_cpu, ci)[ix, iy, iz] = ix + (iy-1)*size(getfield(V_B_cpu, ci), 1) + (iz-1)*size(getfield(V_B_cpu, ci), 1)*size(getfield(V_B_cpu, ci), 2)
                end
            end
            V_B = to_device_field(V_B_cpu)
            V_A = @VectorField((nx, ny, nz))
            @parallel copy_vectorfield!(V_A, V_B)
            ref_3D_x = [ix + (iy-1)*size(V_B.x,1) + (iz-1)*size(V_B.x,1)*size(V_B.x,2) for ix=1:size(V_B.x,1), iy=1:size(V_B.x,2), iz=1:size(V_B.x,3)]
            ref_3D_y = [ix + (iy-1)*size(V_B.y,1) + (iz-1)*size(V_B.y,1)*size(V_B.y,2) for ix=1:size(V_B.y,1), iy=1:size(V_B.y,2), iz=1:size(V_B.y,3)]
            ref_3D_z = [ix + (iy-1)*size(V_B.z,1) + (iz-1)*size(V_B.z,1)*size(V_B.z,2) for ix=1:size(V_B.z,1), iy=1:size(V_B.z,2), iz=1:size(V_B.z,3)]
            @test all(Array(V_A.x) .== ref_3D_x)
            @test all(Array(V_A.y) .== ref_3D_y)
            @test all(Array(V_A.z) .== ref_3D_z)
        end;
        @testset "BVectorField to Data.Fields.Device.BVectorField" begin
            # BVectorField: same as VectorField (single shared alias parameter). `@all(BV.<comp>)` is bounded by `@within("@all", BV.<comp>)` per component (e.g. `BV.x = (nx+1, ny, nz)` with padding=false). Same CPU-mirror + `to_device_field` pattern and per-component `ref_*` as VectorField above.
            @parallel function copy_bvectorfield!(A::BVectorField, B::BVectorField)
                @all(A.x) = @all(B.x)
                @all(A.y) = @all(B.y)
                @all(A.z) = @all(B.z)
                return
            end
            BV_B_tmpl = @BVectorField((nx, ny, nz))
            BV_B_cpu  = NamedTuple{keys(BV_B_tmpl)}(map(values(BV_B_tmpl)) do comp
                parent_cpu = Array{$FloatDefault}(undef, size(comp.parent))
                Base.SubArray(parent_cpu, comp.indices)
            end)
            for ci in (:x, :y, :z)
                for iz in 1:size(getfield(BV_B_cpu, ci), 3), iy in 1:size(getfield(BV_B_cpu, ci), 2), ix in 1:size(getfield(BV_B_cpu, ci), 1)
                    getfield(BV_B_cpu, ci)[ix, iy, iz] = ix + (iy-1)*size(getfield(BV_B_cpu, ci), 1) + (iz-1)*size(getfield(BV_B_cpu, ci), 1)*size(getfield(BV_B_cpu, ci), 2)
                end
            end
            BV_B = to_device_field(BV_B_cpu)
            BV_A = @BVectorField((nx, ny, nz))
            @parallel copy_bvectorfield!(BV_A, BV_B)
            ref_3D_x = [ix + (iy-1)*size(BV_B.x,1) + (iz-1)*size(BV_B.x,1)*size(BV_B.x,2) for ix=1:size(BV_B.x,1), iy=1:size(BV_B.x,2), iz=1:size(BV_B.x,3)]
            ref_3D_y = [ix + (iy-1)*size(BV_B.y,1) + (iz-1)*size(BV_B.y,1)*size(BV_B.y,2) for ix=1:size(BV_B.y,1), iy=1:size(BV_B.y,2), iz=1:size(BV_B.y,3)]
            ref_3D_z = [ix + (iy-1)*size(BV_B.z,1) + (iz-1)*size(BV_B.z,1)*size(BV_B.z,2) for ix=1:size(BV_B.z,1), iy=1:size(BV_B.z,2), iz=1:size(BV_B.z,3)]
            @test all(Array(BV_A.x) .== ref_3D_x)
            @test all(Array(BV_A.y) .== ref_3D_y)
            @test all(Array(BV_A.z) .== ref_3D_z)
        end;
        @testset "TensorField to Data.Fields.Device.TensorField" begin
            # TensorField's number of components (`N*(N+1)/2` for `N`-dimensional `gridsize`) is always distinct from the per-component array dimensionality (`N`), so the host-side alias is instantiated with a SEPARATE parameter for the number of components and the per-component array dimensionality. With `padding=true` each component (e.g. `T.xx = (nx, ny-2, nz-2)`, `T.yy = (nx-2, ny, nz-2)`, ...) has its OWN inner-region shape. `@parallel copy_tensor_3D!(A, B)` auto-ranges `ixa, iya, iza` over the cross-component maximum, but each per-component write via `@all(T.<comp>)` is bounded by `@within("@all", T.<comp>)` against that component's own bounds, so the kernel body serves with padding enabled or disabled (no code changes required from the user side, exactly as the padding design intends — see the comment on the `VectorField to Data.Fields.Device.VectorField` sub-testset above for the rationale). To avoid scalar indexing on GPU-backed source memory, a CPU mirror is built from the backend template and pre-filled on the host with the canonical `ix + (iy-1)*size(comp,1) + (iz-1)*size(comp,1)*size(comp,2)` pattern (via a Julia `for` loop over each component's own `CartesianIndices`), then transferred to the active backend with `to_device_field`. The kernel performs a pure component-wise copy with `@all`. Named component access (`T.xx`, `T.yy`, `T.zz`, `T.xy`, `T.xz`, `T.yz`) is used for readability, and each `ref_*` is computed from the component's own `size(...)` so the @test references match `T_B` exactly, verifying that the runtime launch and host-to-device conversion dispatch the aliased kernel signature correctly regardless of the per-component-shape variation enabled by padding. The 1-D and 2-D variants originally present here have been removed in favour of this 3-D variant (only FiniteDifferences3D is loaded in this file, so 1-D/2-D `@parallel` kernels are not supported here either — see the leading comment of the `Fields.Field to Data.Fields.Device.Field` sub-testset above).
            @parallel function copy_tensor_3D!(A::TensorField, B::TensorField)
                @all(A.xx) = @all(B.xx)
                @all(A.yy) = @all(B.yy)
                @all(A.zz) = @all(B.zz)
                @all(A.xy) = @all(B.xy)
                @all(A.xz) = @all(B.xz)
                @all(A.yz) = @all(B.yz)
                return
            end
            T_B_tmpl = @TensorField((nx, ny, nz))
            T_B_cpu  = NamedTuple{keys(T_B_tmpl)}(map(values(T_B_tmpl)) do comp
                parent_cpu = Array{$FloatDefault}(undef, size(comp.parent))
                Base.SubArray(parent_cpu, comp.indices)
            end)
            for ci in (:xx, :yy, :zz, :xy, :xz, :yz)
                for iz in 1:size(getfield(T_B_cpu, ci), 3), iy in 1:size(getfield(T_B_cpu, ci), 2), ix in 1:size(getfield(T_B_cpu, ci), 1)
                    getfield(T_B_cpu, ci)[ix, iy, iz] = ix + (iy-1)*size(getfield(T_B_cpu, ci), 1) + (iz-1)*size(getfield(T_B_cpu, ci), 1)*size(getfield(T_B_cpu, ci), 2)
                end
            end
            T_B = to_device_field(T_B_cpu)
            T_A = @TensorField((nx, ny, nz))
            @parallel copy_tensor_3D!(T_A, T_B)
            ref_3D_xx = [ix + (iy-1)*size(T_B.xx,1) + (iz-1)*size(T_B.xx,1)*size(T_B.xx,2) for ix=1:size(T_B.xx,1), iy=1:size(T_B.xx,2), iz=1:size(T_B.xx,3)]
            ref_3D_yy = [ix + (iy-1)*size(T_B.yy,1) + (iz-1)*size(T_B.yy,1)*size(T_B.yy,2) for ix=1:size(T_B.yy,1), iy=1:size(T_B.yy,2), iz=1:size(T_B.yy,3)]
            ref_3D_zz = [ix + (iy-1)*size(T_B.zz,1) + (iz-1)*size(T_B.zz,1)*size(T_B.zz,2) for ix=1:size(T_B.zz,1), iy=1:size(T_B.zz,2), iz=1:size(T_B.zz,3)]
            ref_3D_xy = [ix + (iy-1)*size(T_B.xy,1) + (iz-1)*size(T_B.xy,1)*size(T_B.xy,2) for ix=1:size(T_B.xy,1), iy=1:size(T_B.xy,2), iz=1:size(T_B.xy,3)]
            ref_3D_xz = [ix + (iy-1)*size(T_B.xz,1) + (iz-1)*size(T_B.xz,1)*size(T_B.xz,2) for ix=1:size(T_B.xz,1), iy=1:size(T_B.xz,2), iz=1:size(T_B.xz,3)]
            ref_3D_yz = [ix + (iy-1)*size(T_B.yz,1) + (iz-1)*size(T_B.yz,1)*size(T_B.yz,2) for ix=1:size(T_B.yz,1), iy=1:size(T_B.yz,2), iz=1:size(T_B.yz,3)]
            @test all(Array(T_A.xx) .== ref_3D_xx)
            @test all(Array(T_A.yy) .== ref_3D_yy)
            @test all(Array(T_A.zz) .== ref_3D_zz)
            @test all(Array(T_A.xy) .== ref_3D_xy)
            @test all(Array(T_A.xz) .== ref_3D_xz)
            @test all(Array(T_A.yz) .== ref_3D_yz)
        end;
        #TODO: re-enable these tests once memopt supports padding=true.
        # @static if $package != $PKG_KERNELABSTRACTIONS
            # nxyz = (8, 8, 8)
        #     @testset "memopt with named-tuple component optvars/optranges" begin
        #         # Regression test for dotted field identifiers (`V.z`, `BV.z`) in `optvars`/`optranges`. The explicit dotted identifiers select a single component of a `@VectorField`/`@BVectorField` for memory optimization. The output field is sized to match the respective finite-difference result (`@d_za(V.z)` -> `(nx-2,ny-2,nz-2)`; `@d_zi(BV.z)` -> `(nx-2,ny-2,nz)`), so `@all(A2)` writes the whole output. The macro-expansion shape is verified on every backend; the runtime result is verified against a CPU array-programming reference on the GPU backends, where the memory optimization preserves numerical results (the padding=true xPU code path is exercised here, in the same way as the default padding=false path in the first test set above).
        #         @parallel memopt=true loopsize=3 optvars=V.z optranges=(V.z=(0:1,0:1,-1:1),) function fd_memopt_vector_z!(A2, V)
        #             @all(A2) = @d_za(V.z)
        #             return
        #         end
        #         call = @prettystring(2, @parallel fd_memopt_vector_z!(A2, V))
        #         @test occursin(".memopt", call)
        #         @test occursin("fd_memopt_vector_z!", call)
        #         @parallel memopt=true loopsize=3 optvars=BV.z optranges=(BV.z=(0:1,0:1,-1:1),) function fd_memopt_bvector_z!(A2, BV)
        #             @all(A2) = @d_zi(BV.z)
        #             return
        #         end
        #         call = @prettystring(2, @parallel fd_memopt_bvector_z!(A2, BV))
        #         @test occursin(".memopt", call)
        #         @test occursin("fd_memopt_bvector_z!", call)
        #         @static if $package in ($PKG_CUDA, $PKG_AMDGPU)
        #             # `V.z` (`@VectorField` z-component) has size `(nx-2,ny-2,nz-1)`, so
        #             # `@d_za(V.z)` has size `(nx-2,ny-2,nz-2)`; `BV.z` (`@BVectorField`
        #             # z-component) has size `(nx,ny,nz+1)`, so `@d_zi(BV.z) = @inn_xy(@d_za(BV.z))`
        #             # has size `(nx-2,ny-2,nz)`. Quadratic synthetic data makes the first
        #             # z-difference vary across the domain (a non-trivial check).
        #             A2     = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]-2))
        #             A2_ref = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]-2))
        #             V      = @VectorField(nxyz)
        #             copy!(V.z, [(ix + (iy-1)*size(V.z,1) + (iz-1)*size(V.z,1)*size(V.z,2))^2 for ix=1:size(V.z,1), iy=1:size(V.z,2), iz=1:size(V.z,3)])
        #             @parallel memopt=true fd_memopt_vector_z_p!(A2, V)
        #             A2_ref .= V.z[:, :, 2:end] .- V.z[:, :, 1:end-1]
        #             @test all(Array(A2) .== Array(A2_ref))
        #             A2     = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]))
        #             A2_ref = @Field((nxyz[1]-2, nxyz[2]-2, nxyz[3]))
        #             BV     = @BVectorField(nxyz)
        #             copy!(BV.z, [(ix + (iy-1)*size(BV.z,1) + (iz-1)*size(BV.z,1)*size(BV.z,2))^2 for ix=1:size(BV.z,1), iy=1:size(BV.z,2), iz=1:size(BV.z,3)])
        #             @parallel memopt=true fd_memopt_bvector_z_p!(A2, BV)
        #             A2_ref .= BV.z[2:end-1, 2:end-1, 2:end] .- BV.z[2:end-1, 2:end-1, 1:end-1]
        #             @test all(Array(A2) .== Array(A2_ref))
        #         end
        #     end;
        @testset "double_buffer_args and double_buffering_opt" begin
            @parallel function db_probe!(Pt::Fields.Field2B, V::Fields.BVectorField2B, A::Fields.Field)
                @all(Pt) = @all(V)
                @all(A) = @all(Pt)
                return
            end
            Pt_p = @Field2B((4, 5, 6))
            V_p  = @BVectorField2B((4, 5, 6))
            A_p  = @Field((4, 5, 6))
            metadata = @metadata db_probe!(Pt_p, V_p, A_p)
            @test isdefined(metadata, :double_buffer_args)
            @test metadata.double_buffer_args == (1, 2)
            @test isdefined(metadata, :double_buffering_opt)
            @test metadata.double_buffering_opt == false
            @parallel function plain!(A, B)
                @all(A) = @all(B) + 1.0
                return
            end
            A_plain = @zeros(4, 5, 6)
            B_plain = @ones(4, 5, 6)
            metadata_plain = @metadata plain!(A_plain, B_plain)
            @test !isdefined(metadata_plain, :double_buffer_args)
            @test isdefined(metadata_plain, :double_buffering_opt)
            @test metadata_plain.double_buffering_opt == true
        end;
        # end
        # `@require`-gated pre-testset: the runtime launches rely on the host-side [T]Data submodules being populated on the default CPU host code path, so pre-conditions use `@require` (never `@test`).
        @testset "host-side [T]Data submodules populated" begin
            @require isdefined(@__MODULE__, :Data)
            @require isdefined(@__MODULE__, :TData)
            @require isdefined(Data, :Fields)
            @require isdefined(Data, :Number)
            @require isdefined(Data, :Index)
            @require isdefined(Data.Fields, :Device)
            @require isdefined(TData, :Fields)
            @require isdefined(TData.Fields, :Device)
            @test true
        end;
    end;
))

end == nothing || true;
