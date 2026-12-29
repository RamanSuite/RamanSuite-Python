# Contributing

## Report a problem

* In the program: **Help > Report a problem**, or open an issue here.
* Say what you did, what you expected, what happened.
* After a crash, RamanSuite offers a report: read it, then attach it.

## Change the code

1. `uv sync`
2. Work on your own branch.
3. `uv run pytest`: all tests pass.
4. Open a pull request: what changed and why.

## Rules

* Formulas are checked against `tests/data`; change a reference only with a reason.
* `src/ramansuite` has no Qt in it; the program is in `src/ramansuite_app`.
* Plain words in the interface; no long dashes or double hyphens anywhere.
* No personal information (names, e-mail addresses, own folder paths).

## Releases

* Tests run on every push to `main` and every pull request.
* Push a tag (`v1.0.1`) to build the installer and publish a release.

## Help pages

After changing the window: `uv run python tools/make_help_shots.py`, then `uv run python tools/build_guide.py`.
