# Building FoilCFD

Verified 2026-06-11 on the primary dev machine (Windows 11 Pro, VS 2022
Enterprise 17.14 / MSVC 19.44, CMake 3.31.7, RTX 5090 driver 596.36).

## Exact verified commands

From the repository root, in PowerShell:

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -T cuda=12.9
cmake --build build --config Release
```

Run the app:

```powershell
.\build\Release\FoilCFD.exe              # interactive
.\build\Release\FoilCFD.exe --selftest   # 200 steps + screenshots\selftest.png, prints MLUPS + PASS
```

Run the tests:

```powershell
ctest --test-dir build -C Release
```

All seven tests must pass. Three are host-only (`test_units`, `test_airfoil`,
`test_voxelizer`); four carry the `gpu` CTest label and need a physical CUDA
card (`cuda_smoke`, `m0_taylor_green`, `m1_cavity`, `m2_cylinder` — the plan
§10 physics milestones; observed runtimes on the dev 5090: ~0.1 s / 1.7 s /
2 s / 12 s). On a machine without a GPU, run the host set only:

```powershell
ctest --test-dir build -C Release -LE gpu
```

## Headless library (`foilcfd`), Windows and Linux

The solver also builds as a shared library with a plain C ABI
(`include/foilcfd/foilcfd.h`): no window, no OpenGL, no ImGui, so it builds
and runs on a machine without a display. Beside it come `foilcfd_run` (a JSON
case in, a JSON result out) and `test_capi` (the C ABI test). The CUDA runtime
is linked statically: the library needs only the NVIDIA driver at run time.

The `lib-*` presets in `CMakePresets.json` turn the app off
(`FOILCFD_BUILD_APP=OFF`, so GLFW and ImGui are never fetched) and build into
`out/build/<preset>/`, never into the app's `build/` folder.

Windows (VS 2022, CUDA 12.9 toolset; any CUDA 12.8 or newer works):

```powershell
cmake --preset lib-windows             # Turing to Blackwell (75;86;89;120)
cmake --build --preset lib-windows
.\out\build\lib-windows\bin\Release\test_capi.exe
```

Linux (CUDA 12.8 or newer; point `CMAKE_CUDA_COMPILER` at its `nvcc` if an
older one is first on `PATH`):

```bash
cmake --preset lib-linux -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build --preset lib-linux -j
./out/build/lib-linux/bin/Release/test_capi
```

`lib-windows-native` and `lib-linux-native` compile for the card in the
machine only (faster development builds). The outputs land together in
`out/build/<preset>/bin/<config>/` (`foilcfd.dll` or `libfoilcfd.so`,
`foilcfd_run`, `test_capi`); point a host program at that folder.
`cmake --install` copies the library, the runner and the header.

To ship it inside another program, build the runner alone and install the
`runtime` component, which holds the runner and the library and nothing else.
On Linux the install also rewrites the runner's RPATH to `$ORIGIN`, so the
build machine's folder names don't ship:

```bash
cmake --preset lib-linux
cmake --build --preset lib-linux --target foilcfd_run
cmake --install out/build/lib-linux --config Release --component runtime --prefix <dir>
# <dir>/bin: foilcfd_run, libfoilcfd.so (Windows: foilcfd_run.exe, foilcfd.dll)
```

The `dev` component adds the header and the Windows import library. On
Windows the library and the runner need the Microsoft C++ runtime
(`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`); the host ships
it beside them or relies on the installed redistributable.

Every library build records a build stamp: the git commit (with `+dirty` when
tracked files differ from it), the nvcc version and the CUDA architectures.
`foilcfd_version_string()` gives the short form, and `foilcfd_build_info()`
and `foilcfd_run --build-info` give one line of JSON. Neither touches the GPU.
A source drop with no `.git` can pass `-DFOILCFD_BUILD_COMMIT=<hash>`.

The three switches, all ON by default so a plain configure builds exactly what
it always did plus the library:

| Option | Builds |
|---|---|
| `FOILCFD_BUILD_APP` | The interactive app (fetches GLFW and ImGui, links OpenGL) |
| `FOILCFD_BUILD_LIBRARY` | `foilcfd_lib` (files `foilcfd.dll` / `libfoilcfd.so`), `foilcfd_run`, `test_capi` |
| `FOILCFD_BUILD_TESTS` | The CTest suite under `tests/` |

## Critical environment facts (this machine)

- **The `nvcc` on PATH is CUDA 10.1 — never use it.** The `-T cuda=12.9`
  toolset argument makes MSBuild use CUDA 12.9 from
  `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`. The configure
  log must say `CUDA compiler identification is NVIDIA 12.9.x`.
- MSVC 19.44 (VS 17.14) is accepted by nvcc 12.9 as-is —
  `--allow-unsupported-compiler` was NOT needed. If a future VS update breaks
  this, uncomment the `CMAKE_CUDA_FLAGS` line near the top of `CMakeLists.txt`.
- CUDA architectures default to `native` (compiles sm_120 on the 5090). For
  release/distribution builds configure with:

  ```powershell
  cmake -B build -G "Visual Studio 17 2022" -A x64 -T cuda=12.9 -DFOILCFD_CUDA_ARCHS="86;89;120"
  ```

- First configure clones GLFW 3.4 and Dear ImGui (docking) from GitHub via
  FetchContent — network access is required once; afterwards the sources are
  cached in `build/_deps/`.
- The GL loader is the glad2 header bundled with GLFW
  (`build/_deps/glfw-src/deps/glad/gl.h`), instantiated in exactly one TU:
  `src/platform/gl_loader.cpp`. Note: this bundled header exposes core GL
  entry points **up to 3.3** (plus extensions). The context itself is 4.6
  core; see `notes/integration_scaffold.md` before calling newer GL functions.

## Troubleshooting

- *"No CUDA toolset found"*: the `-T cuda=12.9` flag is missing, or the CUDA
  12.9 Visual Studio integration is not installed for VS 2022.
- *Configure picks the wrong CUDA*: delete `build/` entirely and reconfigure —
  CMake caches the compiler choice.
- *TDR timeouts on huge grids*: the solver caps per-present work at ~10 ms,
  but if you push extreme grids consider raising the `TdrDelay` registry key
  (HKLM\System\CurrentControlSet\Control\GraphicsDrivers).
