# mcpelevator model registry

The list of small CPU models that [mcpelevator](https://github.com/mcpelevator/mcpelevator)'s
optional **Local model** can download and run. Keeping it here means the choice of models
changes without an mcpelevator release, and no model list lives in mcpelevator's code.

mcpelevator reads two files from this repository's `main` branch:

- `registry.json`: the published list
- `registry.json.sigstore.json`: its [Sigstore](https://www.sigstore.dev) bundle

An instance refuses a registry that:

- isn't signed by this repository's **Release** workflow on `main`, that is a bundle that
  doesn't verify for the identity
  `https://github.com/mcpelevator/model-registry/.github/workflows/release.yml@refs/heads/main`
  issued by `https://token.actions.githubusercontent.com`;
- has a lower `sequence` than the copy it already holds;
- has a `schema_version` it doesn't know.

Past `expires_at` (90 days after the build), an instance allows no new downloads from that copy.

## What an entry is

One file per model in `entries/<id>.json`. The data model is `scripts/registry_models.py`;
`schema/registry.schema.json` is generated from it. Entries hold **data only**:

- the GGUF file on Hugging Face (`hf`: `repo`, a 40-hex commit `revision`, `filename`), its
  size and SHA-256;
- its context length and the RAM it needs;
- its license and an optional chat template;
- whether to turn the model's thinking off.

An entry can't hold `llama-server` arguments, a host, a port, a key or a file path.
mcpelevator builds the command line itself, so this registry can't change how an instance
runs the engine. Text fields are plain text. `min_engine_build` is optional: the build step
fills it with the oldest llama.cpp build a passing check used.

## How a model gets in

1. Open a pull request adding `entries/<id>.json`.
2. CI validates it, then on x64 and arm64 runners it:
   - downloads the model from Hugging Face at the pinned revision and checks its size and
     SHA-256;
   - starts it in the pinned llama.cpp engine (`engine.json`);
   - runs the tool-calling check: five [pydantic-evals](https://ai.pydantic.dev/evals/) cases
     driving a [pydantic-ai](https://ai.pydantic.dev) agent, the client stack mcpelevator's
     agent uses. The cases: pick the right tool, pass an integer argument, call a tool with no
     arguments, act on a tool's result, answer without a tool when none fits. A model that
     fails any case is not published.
3. Merge it. It is published at the next release.

To withdraw a model, remove its entry and add `{ "id", "sha256", "reason" }` to
`withdrawn.json`. Instances that already downloaded it then refuse to start it and show the
reason.

## Releasing (maintainer)

Run **Release** (Actions → Release → Run workflow, on `main`). It checks every model on x64 and
arm64, then waits for approval in the `release` environment. Once approved it builds
`registry.json` (sequence + 1, every entry needs a passing x64 check), signs it with Sigstore
keyless signing, verifies the signature, and commits `registry.json` and its bundle to `main`.
No signing key exists anywhere: the signature is bound to the workflow's identity.

If the release withdraws a model because it's unsafe, also raise mcpelevator's embedded
minimum sequence to this release's sequence. An instance never accepts a sequence below the
highest one it has seen, and a fresh install never accepts one below that embedded minimum,
so once an mcpelevator release carries it, an older signed copy can't bring the model back.

The weekly CI run fails three weeks before the registry expires, as a reminder to release.

## Setting up (once)

1. Make this repository public, so instances can fetch from it.
2. In Settings → Environments, create `release` with required reviewers (the maintainers).
   If `main` is protected, let GitHub Actions push to it.
3. Pin the engine: run **Pin engine**, then merge the pull request it opens. `engine.json`
   records the llama.cpp release, the build release that holds its files, and the size and
   SHA-256 of each prebuilt Ubuntu CPU build; the workflow fails unless each file carries
   llama.cpp's build-provenance attestation (`gh attestation verify`). mcpelevator pins its
   own engine in its code; keep the two on the same release.
4. Release, as above.

## Tool

`scripts/registry_tool.py` (`validate`, `schema`, `check-model`, `build`, `verify`,
`pin-engine`) needs Python 3.12 and `requirements.txt` (exact pins; `requirements.lock` adds every
transitive package with its hashes, and every workflow installs from it with `--require-hashes`;
regenerate it with `uv pip compile requirements.txt --universal --python-version 3.12
--generate-hashes -o requirements.lock` after changing a pin). Its tests run offline against a fake
`llama-server`:

```sh
pip install -r requirements.txt
python scripts/registry_tool.py validate
python -m unittest discover -s tests
python scripts/registry_tool.py check-model qwen3-1.7b-q8_0   # needs engine.json; downloads
```
