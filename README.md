# Three AND gates for conflict-free shared memory

[Try the cyclic example](cyclic-addresses.json) with the offline Python verifier. Under the specified ownership and access model the best linear peak sum is 144 and a quadratic layout achieves 120. The reduction concerns modeled load. Single-device timings and slower cases appear below.

Research software and measurements. AI-assisted implementation and analysis. No peer review or priority claim. Related work includes [Sharp Limits of Row-XOR Swizzling](https://doi.org/10.5281/zenodo.24834241).

## Offline verification

Run these commands from the repository root. The Python checks require Python 3.10 or newer and use only its standard library. Keep assertions enabled. The optional JavaScript cross-checks were run with Node.js 22.12.0. No GPU connection, installation or network access is needed.

```sh
python -B reproduce.py
python -B reproduce.py --node
```

The second command includes the first. On the development machine the complete CPU run took tens of seconds. A quick check of the principal example is `python -B orbit.py` followed by `python -B audit.py`. The first certificate reduces 1,946,025 pairs of three-spaces to 52 profiles. The second program rebuilds the 134 cyclic offset tables and verifies all 548,864 offsets against the store addresses. It checks 180 additional logged cases, reports position-sensitive digests of logical CPU reference results and reanalyzes the recorded times. It does not read device memory.

|Checks or use|Sources|Recorded result|
|---|---|---|
|Selected phases and changes of lane assignment|`phase_checks.py`|`phase_checks.json`|
|Linear optimum, exact synthesis, small exhaustive tests, mixed bank widths|`bank_layout.py`, `verify_layout.py`, `mixed_widths.py`|`validation.json`|
|Independent enumeration of kernels and covers|`verify.mjs`|`kernels.txt`|
|Additive, modular affine and XOR masks in the original axes|`row_shifts.mjs` with and without `--modular`|`rows.txt`, `rows-modular.txt`|
|Cyclic family and either nonlinear alternative|`orbit.py`|`orbit.json`|
|Cyclic case with per-row odd multipliers and offsets|`modular.py` and `modular_orbits.mjs`|`modular.json` and `modular-orbits.txt`|
|Reanalysis of raw events|`summarize.py`, `audit.py`|`measurements.csv`, `timing-audit.json`|

The small exhaustive test includes all 40,320 permutations of eight items for width profiles of length at most five using widths one and two. Other tests cover deterministic samples of larger widths and instances. The two modular enumerations use different representations and traversal implementations. Each checks that all 97 × 32⁷ normalized candidates are accounted for by its pruning certificate.

## Analyze a concrete trace

```sh
python -B trace_layout.py --input cyclic-addresses.json
python -B trace_layout.py --input cyclic-addresses.json --table
python -B trace_layout.py --input cyclic-addresses.json --cuda
python -B trace_layout.py --example partial
python -B bank_layout.py --example balanced --bits 3
python -B mixed_widths.py
```

The trace format in [cyclic-addresses.json](cyclic-addresses.json) is a JSON object with integer `item_bytes` equal to 4 or 16 and a list `operations` of lists of byte offsets. Offsets are relative to an aligned 1 KiB tile and must be multiples of the item size. Supply each operation in lane order. The checker splits it into consecutive groups of 32 scalar requests or eight vector requests. Use distinct offsets within every group. Broadcast and incomplete groups are outside this interface.

For the cyclic example the reported `minimum_linear_peak_sum` is 144, while `result_by_operation` contains fifteen eights. The `--cuda` option emits a reference function like [cyclic-address.cuh](cyclic-address.cuh). It maps an **item index to an item index**. Apply it to both writes and reads. The CPU tests verify the emitted text. The measurements used generated PTX and separate offset tables. We have not compiled this header with a CUDA C++ compiler.

We also compiled the generated header as host C++ and checked all 64 input indices and all 120 phases. To repeat this optional test in an x64 Visual Studio 2022 Developer Command Prompt with an existing `build` directory, run the following.

```bat
cl.exe /nologo /EHsc /O2 /W4 /Fo:build\verify_header.obj /Fe:build\verify_header.exe verify_header.cpp
build\verify_header.exe
```

The program reports `64 indices, 120 phases, identity 144, quadratic 120` and returns zero on success.

When all cosets are present, the exact solver can return `proved_infeasible`. With selected phases or non-affine inputs, `unresolved` means that the searches performed did not find a layout. Those searches check all linear kernels and, for vector inputs, all row XOR masks up to common translation. A `solved` result is always verified against the supplied phases.

For general all-coset instances use `bank_layout.py --input FILE` with an object such as `{"n":6,"patterns":[[1,2,4],[3,29,37]]}`. Integers are binary vectors with bit zero least significant. Each pattern supplies `n-3` independent direction vectors. The implementation is for small tiles. The bound on the circuit search is polynomial in the tile size but exponential in the bit dimension.

## Understand the measurements

On the recorded RTX 4070 Ti SUPER, the 128-step cyclic recurrence had median CUDA-event times of 221.184 µs under identity and 188.416 µs under either nonlinear alternative. The median of the 11 within-round identity/quadratic ratios was 1.174. In a separate exploratory analysis, the fastest of the other 132 entries was selected anew in each round, excluding both nonlinear alternatives. Those minimum times divided by the quadratic times had median 1.169. The same experiment had 131 distinct pairs of owner assignment and table, including repetitions across the named comparisons. The two nonlinear alternatives had indistinguishable displayed medians. Quadratic won three direct comparisons, lost seven and tied one.

The 15-read cyclic experiment launched 528 blocks of 256 threads, each using 16 KiB of shared memory. All blocks reused four input tiles totaling 4 KiB and a 16 KiB offset table. They wrote disjoint outputs. The timed kernel loads the tables and payload, updates both shared buffers, synchronizes and writes its output. Table construction, host-to-device transfers, initial reordering and any conversion of outputs back to another interface are excluded. Each layout used the same compiled entry point. The device results were compared word by word with the CPU on two blocks before timing. The noncyclic recurrences checked one block and used distinct per-block inputs during timing.

Clocks were free to vary and GPU utilization samples before and after the cyclic test were 93% and 65%. They cannot resolve the concurrent load for each launch. There was no machine-code audit or hardware bank-conflict counter capture. The eight-lane grouping for vector instructions is a model. No application-level performance inference follows. The moving scalar implementation was slower, and control cases expose some cost of generating addresses.

```sh
python -B summarize.py
python -B summarize.py --all --csv new-measurements.csv
python -B audit.py
```

The six logs have 5,254 post-warmup observations across 314 case/variant entries. The `us` arrays retain the event times in microseconds in round order. The `events_us` total additionally counts verification and warmup launches. Each round shuffled the test order. Each time ratio uses the identity entry of that round. The `lo` and `hi` columns are order statistics defined in `summarize.py`. The spread is descriptive, with no filtering or statistical confidence interpretation. The arithmetic checksums printed by the reference scripts are only diagnostics. See `timing-audit.json` for the full CPU SHA-256 fingerprints of the first block in logical order.

## Optional device runs

Only the following commands launch GPU work. These scripts use CUDA Driver API calls via `ctypes` on device ordinal zero. They require an NVIDIA GPU and a driver accepting PTX 7.0 targeted at `sm_75`. The recorded run used Windows, compute capability 8.9 and driver 610.88. A CUDA C++ toolchain is unnecessary for these tests. The scripts disable the driver disk cache for the calling process. They query `nvidia-smi` if available. Each script stops a timing run if cumulative event time crosses its test limit. Avoid running on a device needed for other jobs.

Run a correctness check by omitting `--measure` and `--json`. This still uses the GPU. The following replay commands save new files. Keep the six original logs intact.

```sh
python -B cuda_bench.py --measure --rounds 21 --json new-scalar.json
python -B vector_bench.py --measure --rounds 21 --json new-vector.json
python -B vector_bench.py --measure --rounds 21 --audit --seed 90191 --json new-a.json
python -B vector_bench.py --measure --rounds 21 --audit --seed 90192 --json new-b.json
python -B recurrence.py --measure --rounds 21 --seed 433119 --json new-recurrence.json
python -B orbit_bench.py --measure --rounds 11 --seed 831941 --json new-cyclic.json
```

The corresponding originals in this order are `rtx4070tis.json`, `vector4070tis.json`, `audit_a.json`, `audit_b.json`, `recurrence4070tis.json` and `orbit4070tis.json`. The offline checks target those original conditions and file names. Compare replay logs separately, allowing for new clocks, scheduling, cache effects and driver behavior.

