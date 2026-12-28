# Third-party notices

Filo's original code, protocol text, and documentation are licensed under
`AGPL-3.0-or-later`. The items below remain under their owners' terms and are not
relicensed by Filo. The optional [commercial licensing route](COMMERCIAL-LICENSING.md) covers only
material Matteo Dante owns or is authorized to sublicense; it does not override these notices.

## uv

When `uv` is absent, the bootstrap installers download the official uv 0.14.0 platform archive
directly from its immutable GitHub release. Filo does not include or host the uv executable.
The archive and release checksum manifest are verified before installation.

Filo selects uv's MIT license option, verifies its text from uv's pinned source commit, and
installs the complete verified license next to the downloaded executable as `uv-LICENSE-MIT`.

> MIT License
>
> Copyright (c) 2025-2026 Astral Software Inc.
> Copyright (c) 2026 OpenAI
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
> NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
> OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Upstream: <https://github.com/astral-sh/uv/tree/0.14.0>

## WHO-5 Well-Being Index

`src/filo/wellbeing.py` reproduces the five statements, the answer scale, and the instructions of
the World Health Organization-Five Well-Being Index (WHO-5) without modification, and shows the
attribution with every `/wellbeing` view.

- English original: World Health Organization. The World Health Organization-Five Well-Being Index
  (WHO-5). Geneva: World Health Organization; 2024. License: CC BY-NC-SA 3.0 IGO
  (<https://creativecommons.org/licenses/by-nc-sa/3.0/igo>). WHO does not endorse Filo.
- Italian: the translation by the Psychiatric Research Unit, WHO Collaborating Centre in Mental
  Health, Frederiksborg General Hospital (© Psychiatric Research Unit), published by WHO with the
  WHO-5. WHO states that it did not create the translation and is not responsible for its content
  or accuracy; the English version is the binding one.

Source: <https://www.who.int/publications/m/item/WHO-UCN-MSD-MHE-2024.01>, checked 2026-10-16. The
WHO-5 text stays under its own licence and is not relicensed by this repository; its
non-commercial term is not waived by a Filo commercial agreement. The current package is not
cleared for unrestricted commercial reuse. Obtain the relevant rightsholders' permissions,
including any translation permissions, or actually omit the restricted text from a commercial
deliverable; disabling its UI is not a substitute. See [LICENSING.md](LICENSING.md).

## Local embedding model

Setup downloads `Qwen/Qwen3-Embedding-0.6B` at commit
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. The model is not included in Filo's wheel or
source distribution. Its official repository metadata identifies it as Apache-2.0, but the pinned
snapshot does not contain a `LICENSE` or `NOTICE` file. Do not mirror or redistribute the model as
part of Filo without a separate licensing review.

Upstream: <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3>

## Python dependencies

Runtime dependencies are declared in `pyproject.toml`, resolved in `uv.lock`, and installed as
separate upstream distributions. They are not vendored into Filo's wheel. Each retains its own
license and notices. A self-contained binary, container, offline environment, or mirrored package
set requires a new notice audit against the exact platform artifacts.

## WHO and NICE references

The protocol pack contains original project text plus bibliographic titles and links to official
WHO and NICE pages. It does not distribute their publications, scripts, images, logos, or copied
recommendation text. Those materials remain subject to the owners' terms. Do not add substantive
WHO or NICE content to prompts or distributable protocol files without a specific licensing review.

The evidence behind this notice is recorded in
[`docs/research/third-party-licensing-2026-07-23.md`](docs/research/third-party-licensing-2026-07-23.md).
