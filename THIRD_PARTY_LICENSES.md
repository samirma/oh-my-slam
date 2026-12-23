# Third-party components and licences

oh-my-slam is for personal and research use (`high_level_spec.md` §10). Copyleft components
(AGPL-3.0, GPL, LGPL, MPL) and non-commercial or research-only licences are therefore acceptable
here. Anyone using the project commercially, or offering it as a network service, would have to
re-check every row below. These matter most:

* the AGPL-3.0 components: Ultralytics and its CLIP fork
* the Apple research-only MobileCLIP2 encoder
* the GPL components: the codecs bundled in the OpenCV and pillow-heif wheels

**Redistributed in this repository:**

* 10 of the 19 palette colours in `segmentation/colors.py`
* the label list in `segmentation/data/default_labels.txt`
* five viridis samples in the operator console's colour scales (`service/ui/js/geom.mjs`); it
  vendors no third-party code (specs/ui.md §2), so `service/ui/vendor/` does not exist. A file vendored there later gets a row here with its version and licence
  (`tests/unit/test_service_console.py` fails otherwise).

Every other component is installed by `uv sync` or on the first server start.

**Sources.** Versions are those locked in `uv.lock`, or installed, on 2026-10-07. Licences were
checked online on 2026-09-25, and again on 2026-10-04 for the versions the regenerated lock
changed, through the sources below. The table of every runtime package was generated on
2026-10-07, and that of every development package on 2026-10-08, from `uv.lock` and the
installed metadata in `.venv` (`importlib.metadata`). `tests/unit/test_third_party_licenses.py`
fails when a package of `uv.lock` has no row here.

* PyPI JSON (`https://pypi.org/pypi/<pkg>/json`)
* the Hugging Face model API
* GitHub `LICENSE` files, at the pinned commit for the git dependencies

The contents of binary wheels were read from the installed files. Every licence below has been
confirmed; none is left unverified, except the CUDA-host packages (*CUDA hosts only*), which
are not installed on this machine and say how theirs were read.

## Models and weights (loaded by the inference server)

| Component | Source | Used for | Licence |
|---|---|---|---|
| MoGe-2 ViT-L normal | HF `Ruicheng/moge-2-vitl-normal` | Metric depth, point map, intrinsics; its encoder's class token is the retrieval descriptor | MIT (model card) |
| DINOv2 ViT-L backbone | Part of the MoGe-2 checkpoint; code in `moge/model/dinov2` | MoGe encoder | Apache-2.0 (Meta AI; MoGe README and `facebookresearch/dinov2`) |
| GeoCalib pinhole weights | GitHub release `cvg/GeoCalib` v1.0 (`geocalib-pinhole.tar`, torch hub cache) | Gravity direction | CC-BY-4.0 (weights; GeoCalib README) |
| YOLOE-26x-seg | `yoloe-26x-seg.pt`, downloaded by Ultralytics | Open-vocabulary instance segmentation | AGPL-3.0, or an Ultralytics Enterprise licence |
| MobileCLIP2-B text encoder | `mobileclip2_b.ts`, the Ultralytics TorchScript export of Apple's MobileCLIP2-B | YOLOE text prompts | Apple Machine Learning Research Model License (`apple-amlr`, HF `apple/MobileCLIP2-B`): research purposes only, no commercial use |
| MapAnything, Apache variant | HF `facebook/map-anything-apache` | Metric multi-view poses (mapping fallback) | Apache-2.0 (model card). The default `facebook/map-anything` checkpoint (CC-BY-NC-4.0) is not used. |
| DINOv2 hub code | GitHub `facebookresearch/dinov2` (`main`), fetched by `torch.hub.load` into the torch hub cache when MapAnything builds its encoder; no DINOv2 weights are downloaded (`torch_hub_pretrained=False`: they are in the MapAnything checkpoint) | MapAnything's ViT-G encoder architecture | Apache-2.0 (`LICENSE` of the fetched repository) |

### External multi-view engines (`OH_MY_SLAM_NONE_ENGINE`)

Not distributed with this repository, not installed and not downloaded by it: the user's own
checkout, environment and weights, pinned in `src/oh_my_slam/core/engines/`.

| Component | Source | Used for | Licence |
|---|---|---|---|
| LoopMap | GitHub checkout at `7f1723b`; HF `facebook/loopmap` | Poses and depth of the frames without a prior, in MapAnything's place: the default where it is installed, turned off by `OH_MY_SLAM_NONE_ENGINE=mapanything` | FAIR Noncommercial Research License v1, code and weights. Its "Research Materials" include any outputs or results: a map built with it is under the same terms (noncommercial research only) |

## Python runtime dependencies (`pyproject.toml`)

| Package | Version | Licence | Notes |
|---|---|---|---|
| numpy | 2.5.3 | BSD-3-Clause (plus 0BSD, MIT, Zlib, CC0-1.0 for bundled parts) | |
| scipy | 1.18.1 | BSD-3-Clause | |
| pillow | 12.3.0 | MIT-CMU | |
| opencv-python-headless | 4.14.0.94 | Apache-2.0 (OpenCV) | Wheels ship FFmpeg under LGPL-2.1 (PyPI description). The macOS arm64 wheel also bundles libx264 and libx265 (GPL-2.0-or-later). |
| jsonschema | 4.26.0 | MIT | |
| fastapi | 0.142.2 | MIT | |
| starlette | 1.7.0 | BSD-3-Clause | Also a fastapi dependency; the web service (`server.sh`) imports it directly |
| uvicorn | 0.54.0 | BSD-3-Clause | |
| httpx | 0.28.1 | BSD-3-Clause | |
| pydantic | 2.13.5 | MIT | |
| torch | 2.14.1 | BSD-3-Clause (PyTorch). The PyPI expression also lists Apache-2.0, Apache-2.0 WITH LLVM-exception and BSD-2-Clause for bundled parts. | Server process only |
| torchvision | 0.29.1 | BSD-3-Clause | |
| ultralytics | 8.4.159 | AGPL-3.0 | YOLOE runtime |
| clip (`ultralytics/CLIP` @ a13192f) | 1.0 | AGPL-3.0 (`LICENSE` at the pinned commit) | A fork of OpenAI CLIP, which is MIT |
| moge (`microsoft/MoGe` @ 925b8ed) | 2.0.0 | MIT; `moge/model/dinov2` is Apache-2.0 | The last pre-V3 commit, so MoGe-2 |
| utils3d (`EasternJournalist/utils3d` @ 3fab839) | 1.3 | MIT | MoGe dependency |
| pipeline (`EasternJournalist/pipeline` @ 866f059) | 1.0.0 | MIT | MoGe dependency |
| geocalib (`cvg/GeoCalib` @ 97b8968) | 1.0 | Apache-2.0 (code) | Weights: see above |
| mapanything (`facebookresearch/map-anything` @ 3d10cf7) | 1.1.4 | Apache-2.0 (code) | Weights: see above |

### Notable transitive dependencies

These rows are listed because they are copyleft or otherwise notable. Every runtime package,
with its licence, is in [All runtime packages](#all-runtime-packages-generated) below.

| Package | Version | Licence | Pulled in by |
|---|---|---|---|
| pillow-heif | 1.8.0 | BSD-3-Clause source; **binary wheel GPL-2.0** (it bundles libheif and libde265, LGPL-3.0, and x265, GPL-2.0, per its `LICENSES_bundled.txt`) | MapAnything (oh-my-slam itself reads no HEIC/HEIF) |
| ultralytics-thop | 2.2.2 | AGPL-3.0 | ultralytics |
| ultralytics-platform | 0.1.79 | AGPL-3.0-only | ultralytics |
| certifi | 2026.7.22 | MPL-2.0 | httpx, requests |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | huggingface-hub, clip, MapAnything |
| orjson | 3.12.0 | MPL-2.0 AND (Apache-2.0 OR MIT) | MapAnything |
| pathspec | 1.1.1 | MPL-2.0 | mypy (dev; see [Development tools](#development-tools-dependency-groups-dev-and-build)) |
| trimesh | 5.1.1 | MIT | MoGe, MapAnything (no longer a direct dependency) |
| uniception | 0.1.7 | BSD-3-Clause | MapAnything |

### All runtime packages (generated)

Every package that `uv.lock` resolves for `[project] dependencies`, directly or transitively
(87 packages; the dev group's are in [Development tools](#development-tools-dependency-groups-dev-and-build)).
The licence is what the installed package's metadata states: its `License-Expression`, else its
`License` field, else its licence classifiers, else the heading of its `LICENSE` file. "Required
by" names the packages of this list that depend on it. Versions are those of `uv.lock`.

| Package | Version | Licence (installed metadata) | Required by |
|---|---|---|---|
| annotated-doc | 0.0.5 | MIT | fastapi |
| annotated-types | 0.8.0 | MIT | pydantic |
| antlr4-python3-runtime | 4.9.3 | BSD | hydra-core, omegaconf |
| anyio | 4.15.1 | MIT | httpx, starlette |
| attrs | 26.1.0 | MIT | jsonschema, referencing |
| certifi | 2026.7.22 | MPL-2.0 | httpcore, httpx, requests |
| charset-normalizer | 3.5.2 | MIT | requests |
| click | 8.5.0 | BSD-3-Clause | huggingface-hub, moge, uvicorn |
| clip | 1.0 | AGPL-3.0 (no licence metadata; its LICENSE file) | oh-my-slam (direct) |
| cloudpickle | 3.1.2 | BSD-3-Clause | ultralytics |
| contourpy | 1.4.0 | BSD-3-Clause | matplotlib |
| cycler | 0.12.1 | BSD License | matplotlib |
| einops | 0.8.2 | MIT | uniception |
| fastapi | 0.142.2 | MIT | oh-my-slam (direct) |
| filelock | 4.0.10 | MIT | huggingface-hub, torch, ultralytics |
| fonttools | 4.66.1 | MIT | matplotlib |
| fsspec | 2026.9.0 | BSD-3-Clause | huggingface-hub, torch |
| ftfy | 6.3.1 | Apache-2.0 | clip |
| geocalib | 1.0 | Apache Software License | oh-my-slam (direct) |
| glcontext | 3.0.0 | MIT | moderngl |
| h11 | 0.16.0 | MIT | httpcore, uvicorn |
| hf-xet | 1.6.0 | Apache-2.0 | huggingface-hub |
| httpcore | 1.0.9 | BSD-3-Clause | httpx |
| httpx | 0.28.1 | BSD-3-Clause | oh-my-slam (direct), huggingface-hub, ultralytics-platform |
| huggingface-hub | 1.33.0 | Apache-2.0 | mapanything, moge, timm |
| hydra-core | 1.3.7 | MIT | mapanything |
| idna | 3.20 | BSD-3-Clause | anyio, httpx, requests |
| jaxtyping | 0.3.11 | MIT License | uniception |
| jinja2 | 3.1.6 | BSD License | torch |
| jsonschema | 4.26.0 | MIT | oh-my-slam (direct) |
| jsonschema-specifications | 2025.9.1 | MIT | jsonschema |
| kiwisolver | 1.5.1 | BSD License | matplotlib |
| kornia | 0.8.3 | Apache-2.0 | geocalib |
| kornia-rs | 0.2.0 | Apache Software License | kornia |
| mapanything | 1.1.4 | Apache-2.0 (no licence metadata; its LICENSE file) | oh-my-slam (direct) |
| markupsafe | 3.0.4 | BSD-3-Clause | jinja2 |
| matplotlib | 3.11.2 | Python Software Foundation License | geocalib, moge, ultralytics, uniception, utils3d |
| moderngl | 5.12.0 | MIT | utils3d |
| moge | 2.0.0 | MIT | oh-my-slam (direct) |
| mpmath | 1.3.0 | BSD | sympy |
| networkx | 3.7 | BSD-3-Clause | torch |
| numpy | 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | oh-my-slam (direct), contourpy, matplotlib, moge, opencv-python-headless, scipy, torchvision, trimesh, ultralytics, ultralytics-thop, uniception, utils3d |
| nvidia-ml-py | 13.615.71 | BSD | ultralytics |
| omegaconf | 2.3.1 | BSD License | hydra-core |
| opencv-python-headless | 4.14.0.94 | Apache 2.0 | oh-my-slam (direct), mapanything |
| opentelemetry-api | 1.45.0 | Apache-2.0 | fastapi |
| orjson | 3.12.0 | MPL-2.0 AND (Apache-2.0 OR MIT) | mapanything |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | huggingface-hub, hydra-core, kornia, matplotlib |
| pillow | 12.3.0 | MIT-CMU | oh-my-slam (direct), matplotlib, moge, pillow-heif, torchvision, ultralytics, uniception |
| pillow-heif | 1.8.0 | BSD-3-Clause | mapanything |
| pipeline | 1.0.0 | MIT | oh-my-slam (direct), moge |
| polars | 1.44.2 | MIT License | ultralytics |
| polars-runtime-32 | 1.44.2 | MIT | polars |
| psutil | 7.2.2 | BSD-3-Clause | ultralytics |
| pydantic | 2.13.5 | MIT | oh-my-slam (direct), fastapi |
| pydantic-core | 2.46.5 | MIT | pydantic |
| pygments | 2.21.0 | BSD-2-Clause | pytest, rich |
| pyparsing | 3.3.3 | MIT | matplotlib |
| python-dateutil | 2.9.0.post0 | Dual License (BSD License, Apache Software License) | matplotlib |
| pyyaml | 6.0.3 | MIT | huggingface-hub, omegaconf, timm, ultralytics |
| referencing | 0.37.0 | MIT | jsonschema, jsonschema-specifications |
| regex | 2026.9.29 | Apache-2.0 AND CNRI-Python | clip |
| requests | 2.34.2 | Apache-2.0 | mapanything, ultralytics |
| rpds-py | 2026.9.1 | MIT | jsonschema, referencing |
| safetensors | 0.8.0 | Apache Software License | mapanything, timm |
| scipy | 1.18.1 | BSD License | oh-my-slam (direct), moge, utils3d |
| setuptools | 84.0.0 | MIT | torch |
| six | 1.17.0 | MIT | python-dateutil |
| starlette | 1.7.0 | BSD-3-Clause | oh-my-slam (direct), fastapi |
| sympy | 1.14.0 | BSD | torch |
| termcolor | 3.3.0 | MIT | uniception |
| timm | 1.0.30 | Apache-2.0 | uniception |
| torch | 2.14.1 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT | oh-my-slam (direct), clip, geocalib, kornia, moge, timm, torchvision, ultralytics, ultralytics-thop, uniception |
| torchvision | 0.29.1 | BSD | oh-my-slam (direct), clip, geocalib, moge, timm, ultralytics, uniception |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | clip, huggingface-hub, mapanything |
| trimesh | 5.1.1 | MIT License | mapanything, moge |
| typing-extensions | 4.16.0 | PSF-2.0 | anyio, fastapi, huggingface-hub, opentelemetry-api, pydantic, pydantic-core, referencing, starlette, torch, typing-inspection |
| typing-inspection | 0.4.4 | MIT | fastapi, pydantic |
| ultralytics | 8.4.159 | AGPL-3.0 | oh-my-slam (direct) |
| ultralytics-platform | 0.1.79 | AGPL-3.0-only | ultralytics |
| ultralytics-thop | 2.2.2 | AGPL-3.0 | ultralytics |
| uniception | 0.1.7 | BSD 3-Clause | mapanything |
| urllib3 | 2.8.0 | MIT | requests |
| utils3d | 1.3 | MIT | oh-my-slam (direct), moge |
| uvicorn | 0.54.0 | BSD-3-Clause | oh-my-slam (direct) |
| wadler-lindig | 0.1.7 | Apache Software License | jaxtyping |
| wcwidth | 0.9.1 | MIT License | ftfy |

### CUDA hosts only (Linux x86_64)

`uv.lock` also resolves the environment of the Linux x86_64 CUDA hosts that must run the service
(high_level_spec.md §10). There the PyPI torch wheel pulls in NVIDIA's CUDA libraries and Triton;
none is installed on the serving machine (Apple silicon). Licences from the packages' PyPI
metadata (`license_expression`, else `license`), read on 2026-12-20; the five packages whose
metadata states none carry NVIDIA's licence for that library, as named in the row (not read
from an installed wheel: no CUDA host was at hand). NVIDIA's proprietary licences permit use
and redistribution of these runtime libraries with an application; they are neither copyleft
nor non-commercial.

Open verification on the first install on a CUDA host (README, *Install*): read the licences of
cuda-toolkit, nvidia-cuda-runtime, nvidia-cudnn-cu13, nvidia-nccl-cu13 and nvidia-nvshmem-cu13
from the installed wheels' dist-info (`.venv/lib/python3.12/site-packages/<package>-<version>.dist-info/`:
`METADATA` and its licence files) and correct this table where they differ; confirm there too
that `uv sync` completed, git dependencies and compiled extensions included. Until then the rows
below are PyPI metadata only. A first install on the M4 Max needs no re-check: it adds no
package.

| Package | Version | Licence (PyPI metadata) | Required by |
|---|---|---|---|
| cuda-bindings | 13.5.1 | Apache-2.0 | torch |
| cuda-pathfinder | 1.10.1 | Apache-2.0 | cuda-bindings |
| cuda-toolkit | 13.0.3.0 | none in the metadata; a metapackage of the NVIDIA CUDA libraries below (NVIDIA CUDA Toolkit EULA) | torch (its CUDA extras) |
| nvidia-cublas | 13.1.1.3 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit, nvidia-cudnn-cu13, nvidia-cusolver |
| nvidia-cuda-cupti | 13.0.85 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit |
| nvidia-cuda-nvrtc | 13.0.88 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit, nvidia-cublas |
| nvidia-cuda-runtime | 13.0.96 | none in the metadata; NVIDIA CUDA Toolkit EULA | cuda-toolkit |
| nvidia-cudnn-cu13 | 9.24.0.43 | none in the metadata; NVIDIA cuDNN Software License Agreement | torch |
| nvidia-cufft | 12.0.0.61 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit |
| nvidia-cufile | 1.15.1.6 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit |
| nvidia-curand | 10.4.0.35 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit |
| nvidia-cusolver | 12.0.4.66 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit |
| nvidia-cusparse | 12.6.3.3 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit, nvidia-cusolver |
| nvidia-cusparselt-cu13 | 0.8.1 | NVIDIA Proprietary Software | torch |
| nvidia-nccl-cu13 | 2.30.7 | none in the metadata; BSD-3-Clause (NCCL's `LICENSE.txt`) | torch |
| nvidia-nvjitlink | 13.5.79 | LicenseRef-NVIDIA-Proprietary | cuda-toolkit, nvidia-cufft, nvidia-cusolver, nvidia-cusparse |
| nvidia-nvshmem-cu13 | 3.4.5 | none in the metadata; NVIDIA NVSHMEM Software License | torch |
| nvidia-nvtx | 13.0.85 | Apache 2.0 (`license`; its classifier says Other/Proprietary License) | cuda-toolkit |
| triton | 3.8.0 | MIT | torch |

## External tools (not in `.venv`)

| Component | Version | Used for | Licence |
|---|---|---|---|
| uv | 0.9.18 (installed) | Environment and dependency manager | MIT OR Apache-2.0 |
| Node.js (`node`) | 20.19.6 (installed through nvm; 20 or later required) | Runs the console's logic tests with its built-in test runner (`node --test tests/ui/*.test.mjs`, started by `tests/unit/test_service_console.py`; skipped without `node` 20 or later); development only, not bundled, nothing installed from npm | MIT (Node.js); its bundled dependencies (V8, libuv, OpenSSL, ICU and others) carry their own permissive licences, listed in the distribution's `LICENSE` file |

## Data, specifications and design assets

| Component | Where | Licence |
|---|---|---|
| LVIS vocabulary | Label names curated from LVIS and COCO nouns in `segmentation/data/default_labels.txt`; the ontology URI `https://www.lvisdataset.org/` | LVIS annotations CC-BY-4.0; COCO annotations CC-BY-4.0 (COCO Consortium). No images are used. |
| Viridis colour map | 5 samples in `service/ui/js/geom.mjs` | CC0-1.0 (mpl-colormaps by Nathaniel Smith and Stéfan van der Walt) |
| Distinct-colour palette | Sasha Trubetskoy, "List of 20 Simple, Distinct Colors" (sashamaps.net); 10 colours used (the other 9 palette colours are this project's own) | No licence is stated on the source page, which offers the list for free download. The colours are credited in `segmentation/colors.py`. |

## Development tools (`[dependency-groups] dev` and build)

Every package that `uv.lock` resolves for the `dev` group, directly or transitively (21 packages;
`uv sync` installs them by default). Generated as the runtime table above. click, packaging,
pygments and typing-extensions are runtime packages too.

| Package | Version | Licence (installed metadata) | Required by | Notes |
|---|---|---|---|---|
| ast-serialize | 0.12.1 | MIT | mypy | |
| click | 8.5.0 | BSD-3-Clause | import-linter | Also a runtime package |
| coverage | 7.16.2 | Apache-2.0 | pytest-cov | |
| grimp | 3.17 | BSD 2-Clause License | import-linter | |
| import-linter | 2.15 | BSD 2-Clause License | oh-my-slam (dev, direct) | |
| iniconfig | 2.3.0 | MIT | pytest | |
| librt | 0.16.0 | MIT | mypy | |
| markdown-it-py | 4.2.0 | MIT License | rich | |
| mdurl | 0.1.2 | MIT License | markdown-it-py | |
| mypy | 2.4.0 | MIT | oh-my-slam (dev, direct) | |
| mypy-extensions | 1.1.0 | MIT | mypy | |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | pytest | Also a runtime package |
| pathspec | 1.1.1 | MPL-2.0 | mypy | |
| pluggy | 1.6.0 | MIT | pytest, pytest-cov | |
| pygments | 2.21.0 | BSD-2-Clause | pytest, rich | Also a runtime package |
| pytest | 9.1.1 | MIT | oh-my-slam (dev, direct), pytest-cov, pytest-timeout | |
| pytest-cov | 7.1.0 | MIT | oh-my-slam (dev, direct) | |
| pytest-timeout | 2.4.0 | MIT | oh-my-slam (dev, direct) | |
| rich | 15.0.0 | MIT | import-linter | |
| ruff | 0.16.10 | MIT | oh-my-slam (dev, direct) | |
| typing-extensions | 4.16.0 | PSF-2.0 | import-linter, mypy, pyee | Also a runtime package |
| hatchling (build backend, `>=1.25`, not locked) | — | MIT | `[build-system]` | |

## Opt-in browser tests (`[dependency-groups] browser`)

The packages `uv.lock` resolves for the opt-in `browser` group (2 packages), installed only by
`uv run --group browser pytest -m browser` (never by the default `uv sync` nor the offline gate).
Licences from the packages' PyPI metadata (`license_expression`). The Playwright wheel bundles its
own Node.js driver; no browser is downloaded (`playwright install` is never run: the test launches
the installed Edge or Chrome by channel).

| Package | Version | Licence (PyPI metadata) | Required by | Notes |
|---|---|---|---|---|
| greenlet | 3.5.6 | MIT AND PSF-2.0 | playwright | |
| playwright | 1.66.1 | Apache-2.0 | oh-my-slam (browser, direct) | tests/browser only |

The browsers the test drives are installed by the user, not by this repository (none is
bundled or downloaded); `tests/browser/test_console_browser.py` tries them in this order:

| Component | Version | Used for | Licence |
|---|---|---|---|
| Microsoft Edge (Playwright channel `msedge`) | 159.0.4402.72 (installed) | Driving the operator console in the opt-in browser test | Proprietary: Microsoft Software License Terms (freeware); its Chromium open-source components carry their own licences (BSD-3-Clause and others), listed at `edge://credits` |
| Google Chrome (Playwright channel `chrome`) | 159.0.8154.112 (installed) | The same, when Edge is not installed | Proprietary: Google Chrome Terms of Service (freeware); its Chromium open-source components carry their own licences (BSD-3-Clause and others), listed at `chrome://credits` |
| Chromium (Playwright's own build) | the revision `playwright` pins, only if `playwright install chromium` was run by hand | The same, when neither is installed (else the test is skipped) | BSD-3-Clause (Chromium) and the licences of its third-party components |
