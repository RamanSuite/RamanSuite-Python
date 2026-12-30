# RamanSuite

[![Build](https://github.com/RamanSuite/RamanSuite-Python/actions/workflows/ci.yml/badge.svg)](https://github.com/RamanSuite/RamanSuite-Python/actions/workflows/ci.yml)
[![Version](https://img.shields.io/github/v/release/RamanSuite/RamanSuite-Python)](https://github.com/RamanSuite/RamanSuite-Python/releases)
![Python](https://img.shields.io/badge/python-3.12-blue)

Desktop program for analysing series of Raman spectra, from raw files to a draft paper.
Website: [ramansuite.github.io](https://ramansuite.github.io)

## What it does

1. **Data**: read a folder of spectra; variables (temperature...) from file names.
2. **Correct**: dark, wavenumber calibration, filter response, baseline, normalisation, Bose factor.
3. **Fit**: peaks and backgrounds, fitted over the whole series, with errors.
4. **Peaks**: each peak followed across the series.
5. **Physics**: phonon decay, spectral weight, your own models.
6. **Figures**: publication figures, saved with their numbers.
7. **Report**: a draft paper as PDF, LaTeX or web page.

## Install

From the website or the [Releases](https://github.com/RamanSuite/RamanSuite-Python/releases) page:

* **Windows**: `.msi` installer.
* **macOS**: the `.dmg` is not yet signed by Apple and macOS will not open it; for now, make the app on your Mac
  ([steps](https://ramansuite.github.io/download/#macos)).
* **Linux**: `.deb` for Ubuntu 24.04 LTS (`sudo apt install ./ramansuite-app_*.deb`).
* **MATLAB users**: the [MATLAB add-on](https://github.com/RamanSuite/RamanSuite-Matlab).

## From source

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv sync
uv run ramansuite        # the program
uv run pytest            # the tests
```

Installer: `powershell -ExecutionPolicy Bypass -File tools\build_msi.ps1` (written to `dist/`).

## Layout

| Folder | Contents |
|---|---|
| `src/ramansuite` | the analysis library |
| `src/ramansuite_app` | the desktop program |
| `tests` | tests and reference results |
| `tools` | installer, help pictures, user guide |
| `docs` | contributing, privacy, security, changes |

## Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io), certificate by [SignPath Foundation](https://signpath.org).
Only the Windows installer is signed, built from the tagged source by GitHub Actions. Roles, approval and privacy:
[ramansuite.github.io/code-signing](https://ramansuite.github.io/code-signing/).

## Links

[Contributing](docs/CONTRIBUTING.md) · [Privacy](docs/PRIVACY.md) · [Security](docs/SECURITY.md) · [Changes](docs/CHANGELOG.md) · [License](LICENSE) (MIT)
