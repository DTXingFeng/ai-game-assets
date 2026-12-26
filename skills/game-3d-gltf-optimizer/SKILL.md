---
name: game-3d-gltf-optimizer
description: "Optimize 3D glTF/GLB assets for GPU rendering and VRAM efficiency in pure Python (zero GPU/Blender required): attribute-preserving vertex deduplication, Tom Forsyth post-transform vertex cache optimization (minimizing FIFO ACMR), pre-transform vertex fetch reordering, and multi-material 4x4 block-aligned POT texture atlas merging with RGB edge dilation to collapse draw calls to 1 and prepare textures for KTX2/Basis Universal (BC7/ASTC/ETC1S/UASTC) compression. Automatically delegates to gltfpack/toktx if installed on PATH with 100% pure-Python fallback. Use when the user wants to optimize GLB/glTF draw calls, improve GPU vertex cache ACMR, merge multi-material 3D textures into a POT atlas, prepare 3D assets for KTX2/WebGL/mobile/Godot/Unity/Unreal, or run meshoptimizer/gltfpack-style optimization (3D模型GLB优化, 顶点缓存优化, Forsyth算法, ACMR降低, 顶点读取重排, 多材质贴图合并图集, 减少Draw Call, POT二次幂4x4块对齐, KTX2/BC7/ASTC压缩预处理, gltfpack替代, Godot/Unity/Unreal/WebGL 3D渲染优化)."
---

# 3D glTF/GLB GPU Render & Memory Optimizer

Pure-Python (CPU-only, zero GPU/Blender) 3D `.glb`/`.gltf` optimization pipeline inspired by **meshoptimizer / `gltfpack`** and **Khronos KTX2 / Basis Universal** guidelines. Makes cache-coherent game assets, preserving materials by default and offering an explicitly limited diffuse-only atlas mode for **Godot 4**, **Unity (`glTFast`)**, **Unreal Engine**, **Three.js**, and **Babylon.js**.

## Why Raw AI & Multi-Material GLBs Hurt Frame Rate & VRAM

1. **Scrambled triangle order thrashes the GPU post-transform vertex cache**: Unoptimized meshes often exhibit an **ACMR (Average Cache Miss Ratio)** of `1.8-2.9` vertex shader invocations per triangle instead of the optimal `0.6-0.9`, wasting 2×-4× vertex shading throughput.
2. **Non-linear vertex buffers stall pre-transform memory prefetch**: Random vertex indices force scattered DRAM reads instead of linear cache-line streaming.
3. **Fragmented multi-material submeshes multiply draw calls**: Each separate material primitive triggers a separate draw call and state bind on mobile/WebGL/VR GPUs.
4. **Non-POT / non-4×4-aligned textures break GPU block compression (`KHR_texture_basisu`)**: Khronos KTX2 (`ETC1S`/`UASTC` → `BC7`/`ASTC`/`ETC2`) strictly requires texture dimensions to be **multiples of 4** (with Power-of-Two dimensions recommended for full mipmap compatibility).

## Core Algorithms

1. **Attribute-Preserving Vertex Deduplication**: The default direct glTF path deduplicates exact values across all vertex attributes, including tangents and secondary UVs, preserves triangle count, and retains all original material/texture relationships. It skips unsupported/morph-target or alpha-blended primitives rather than changing their ordering.
2. **Tom Forsyth Linear-Speed Vertex Cache Optimization (2006)**:
   - Models a `32`-entry LRU cache with Forsyth's verified annealed constants: `CacheDecayPower = 1.5`, `LastTriScore = 0.75`, `ValenceBoostScale = 2.0`, `ValenceBoostPower = 0.5`.
   - Evaluates exact **ACMR** (`total_misses / num_triangles`) and **ATVR** (`total_misses / unique_vertices`) against a simulated hardware **FIFO** vertex cache (`--cache-size 16` default).
3. **Pre-Transform Vertex Fetch Reordering**: Remaps vertex buffers in strict first-use order as triangles are drawn (`0, 1, 2, ..., V-1`), verified monotonically in `opt_manifest.json`.
4. **Multi-Material 4×4 Block-Aligned POT Atlas Merging (`--merge-materials`)**:
   - Packs only compatible opaque diffuse/baseColor textures into a Power-of-Two atlas `<= --max-tex-size`.
   - Enforces **4×4 block-aligned tile origins and strides** with `--gutter-px` (default `4`, rounded up to a multiple of 4) so 4×4 BC7/ASTC/ETC1S/UASTC compression blocks never bleed across adjacent material islands.
   - Applies nearest-interior **RGB edge dilation** (`scipy.ndimage.distance_transform_edt`) into the gutter to eliminate bilinear/mipmap seam halos.
   - Remaps UVs in glTF bottom-left coordinates and merges all primitives into a single mesh (**Draw Calls → 1**).
5. **Optional External Tool Auto-Delegation**: If `gltfpack` (`EXT_meshopt_compression`) or `toktx` (`KHR_texture_basisu`) is detected on `PATH`, optionally generates companion `optimized_meshopt.glb` and `atlas_albedo.ktx2` alongside the always-working pure-Python `optimized.glb` and `atlas_albedo.png` (pass `--pure-python` to skip external tools).

## Setup & Dependencies

Requires Python 3.10+ with `numpy`, `scipy`, `Pillow`, and `trimesh`:

```bash
pip install --user numpy scipy Pillow trimesh
```

Script path: `scripts/gltf_optimizer.py`

## CLI Reference

### 1. Optimize a GLB / glTF Asset (`optimize`)

```bash
python3 scripts/gltf_optimizer.py optimize model.glb \
  --output-dir ./opt_out \
  --cache-size 16 \
  --max-tex-size 1024
```

**Options**:
- `--cache-size <int>` (default `16`): Hardware FIFO vertex cache size used to measure `acmr_before` and `acmr_after`.
- `--max-tex-size <int>` (default `1024`): Upper bound for each source image or merged atlas. Default direct path keeps aspect ratio and does not re-encode images within the limit. At a smaller limit every channel is resized; this intentionally reduces resolution, not lossless compression.
- `--merge-materials`: Restricted to opaque textured diffuse-only materials with equivalent factors, simple UVs and no extra attributes, skin, animation, extensions, custom samplers or non-diffuse map slots. Incompatible inputs are rejected; omit this flag to preserve full PBR materials.
- `--gutter-px <int>` (default `4`): Gutter padding around each atlas tile (aligned up to a multiple of 4 for 4×4 block isolation).
- `--pure-python`: Force pure-Python mode even if `gltfpack`/`toktx` are installed on `PATH`.

**Outputs in `--output-dir`**:
- `optimized.glb`: GPU-optimized glTF 2.0 binary reloadable in Godot 4, Unity, Unreal Engine, Three.js, and Babylon.js.
- `atlas_albedo.png`: Merged 4×4 block-aligned POT diffuse atlas (emitted when `--merge-materials` is enabled).
- `opt_manifest.json`: Full metrics (`acmr_before`, `acmr_after`, `acmr_improvement_pct`, `atvr_before`, `atvr_after`, `vertex_fetch_monotonic`, vertex/triangle counts, `draw_calls_before`/`after`, byte sizes, atlas geometry, and external tool status).

The default direct path preserves glTF nodes, material JSON, texture/sampler bindings and all supported vertex attribute values; maps below the size limit are byte-exact. Compressed/unknown glTF extensions are rejected explicitly, and the manifest identifies any primitives skipped, so a successful import is not mistaken for a complete optimization. External companion files require their own fidelity validation.

### 2. Self-Test Verification (`self-test`)

Synthesizes a 3-material textured GLB with scrambled triangle and vertex indices, runs `optimize --merge-materials`, reloads `optimized.glb` via `trimesh`, and asserts `acmr_after < acmr_before`, `draw_calls_after == 1`, monotonic vertex fetch, and 4×4-aligned POT atlas dimensions. An additional synthetic PBR case verifies material and image preservation, tangent retention, and rejection of unsafe atlas merging:

```bash
python3 scripts/gltf_optimizer.py self-test
```

## Engine & KTX2 / Meshopt Integration Notes

- **KTX2 / `KHR_texture_basisu` encoding (when `toktx` / `ktx` is available)**:
  - Color maps (`baseColorTexture`, `emissiveTexture`): encode as **ETC1S** (`--t2 --bcmp --genmipmap --assign_oetf srgb`) for ~0.5 B/px VRAM (~8× smaller than uncompressed RGBA8).
  - Data maps (`normalTexture`, `metallicRoughnessTexture`, `occlusionTexture`): encode as **UASTC** (`--t2 --uastc 2 --zcmp 18 --genmipmap --assign_oetf linear`) for ~1.0 B/px VRAM (16 bytes per 4×4 block) without sRGB distortion.
- **`EXT_meshopt_compression` (`gltfpack`)**: Run `gltfpack -i optimized.glb -o final_meshopt.glb -cc` for ~1 GB/s WebAssembly/native decoding in Three.js (`MeshoptDecoder`), Babylon.js, Unity (`glTFast`), and Godot 4.
- **Rigged / animated characters**: Omit `--merge-materials` if separate material slots or independent skinned/animated nodes must stay distinct (equivalent to `gltfpack -kn -km`).

## Verified References

- **Tom Forsyth  -  Linear-Speed Vertex Cache Optimisation (2006)**: https://tomforsyth1000.github.io/papers/fast_vert_cache_opt.html
- **Khronos `KHR_texture_basisu` glTF 2.0 Extension Specification (4×4 block alignment & DFD color spaces)**: https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_texture_basisu/README.md
- **Khronos 3D Formats Guidelines  -  KTX Developer Guide**: https://github.com/KhronosGroup/3D-Formats-Guidelines/blob/main/KTXDeveloperGuide.md
- **Khronos `EXT_meshopt_compression` & `zeux/meshoptimizer` (`gltfpack`)**: https://github.com/zeux/meshoptimizer
