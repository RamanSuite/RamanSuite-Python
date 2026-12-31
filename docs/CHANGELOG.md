# Changes

Newest first. Each release is a `## <version> · <day> <Month> <year>` section; the website's
"What's new" page is made from this file.

## 0.1.1 · 31 December 2026

### In this release

* Stable release, recommended for everyone: install it over 0.1.0, your projects and settings are kept.
* The sidebar folds to icons: the arrow at its top, Ctrl+B, or Edit > Hide or show the sidebar. The choice is remembered.
* Copy, in the Parameters header, puts every parameter on the clipboard as a table to paste into a spreadsheet: term, name, value, standard error once fitted, bounds and fixed.
* Clear model also clears the names given to the peaks it removes, so a new peak does not inherit one. Ctrl+Z brings them back.
* Adding a peak while zoomed in keeps the zoom.
* The project outputs list scrolls sideways, so long file names are not cut off.
* Zoom out, on a plot's toolbar, zooms out at each press.

## 0.1.0 · 30 December 2026

### In this release

* First release: all seven stages of RamanSuite in one program.
* Installers for Windows (.msi), macOS 14 and later (.dmg) and Ubuntu 24.04 LTS (.deb), and a MATLAB add-on.
* Theme changes without a restart.
* Update check, crash reports and an uninstaller that keeps your projects.
* Corrected marginal Fermi liquid background, `A tanh(hbar w / 2 kB T)`.
* New background: generalized memory function (Fermi liquid to marginal Fermi liquid).
* Help and user guide with new pictures; quicker install and start.

### Known limitations

* The installers are not yet signed: Windows and macOS ask before the first start.
* Data the MATLAB version kept in .mat files needs MATLAB once, to export them.
