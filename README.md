# mcpelevator model registry

The list of small CPU models that [mcpelevator](https://github.com/mcpelevator/mcpelevator)'s
optional **Local model** can download and run. Keeping it here means the choice of models
changes without an mcpelevator release, and no model list lives in mcpelevator's code.

mcpelevator reads two files from this repository's `main` branch:

- `registry.json`: the published list
- `registry.json.sig`: its Ed25519 signature

An instance refuses a registry that:

- is unsigned or badly signed;
- has a lower `sequence` than the copy it already holds;
- has a `schema_version` it doesn't know.

Past `expires_at`, an instance allows no new downloads from that copy.

## What an entry is

One file per model in `entries/<id>.json`, checked against `schema/registry.schema.json`.
Entries hold **data only**:

- where the GGUF is, its size and SHA-256;
- its context length and the RAM it needs;
- its license and an optional chat template;
- whether to turn the model's thinking off.

An entry can't hold `llama-server` arguments, a host, a port, a key or a file path.
mcpelevator builds the command line itself, so this registry can't change how an instance
runs the engine. Download URLs must be `https` and should pin a revision (a Hugging Face
`resolve/<commit>/` URL, not `resolve/main/`). Text fields are plain text.

`min_engine_build` is optional in an entry. When it's absent, the build step fills it with the
oldest llama.cpp build a passing check used, which is the oldest build known to work.

## How a model gets in

1. Open a pull request adding `entries/<id>.json`.
2. CI validates it, then on x64 and arm64 runners it:
   - downloads the model and checks its size and SHA-256;
   - starts it in the pinned llama.cpp engine (`engine.json`);
   - runs the tool-calling check.

   The check covers five cases: picking the right tool, passing an integer argument, calling
   a tool with no arguments, acting on a tool's result, and answering without a tool when
   none fits. A model that fails any case is not published.
3. Merge it. It is published at the next release.

To withdraw a model, remove its entry and add `{ "id", "sha256", "reason" }` to
`withdrawn.json`. Instances that already downloaded it then refuse to start it and show the
reason.

## Releasing (maintainer)

The signing key stays with the maintainer and never reaches CI, so a compromised workflow
can't sign a registry.

1. Run **CI** by hand (Actions → CI → Run workflow) on `main`. That checks every model. Download
   the `report-x64` and `report-arm64` artifacts.
2. Build. This needs a passing x64 report for every entry and adds 1 to the sequence:

   ```sh
   pip install -r requirements.txt
   python scripts/registry_tool.py build --report report-x64.json --report report-arm64.json
   ```
3. Sign it, then commit `registry.json` and `registry.json.sig` together:

   ```sh
   python scripts/registry_tool.py sign --private-key ~/keys/mcpelevator-registry.key
   python scripts/registry_tool.py verify
   ```

If the release withdraws a model because it's unsafe, also raise mcpelevator's embedded
minimum sequence to this release's sequence. An instance never accepts a sequence below the
highest one it has seen, and a fresh install never accepts one below that embedded minimum.
So once a release carries it, an older signed copy can't bring the model back, even on a new
install.

A registry expires 90 days after it's built. The weekly CI run fails three weeks before that,
as a reminder to build and sign again.

## Setting up (once)

1. Make this repository public, so instances can fetch from it.
2. Pin the engine: run **Pin engine** (Actions), then merge the pull request it opens.
   `engine.json` records the llama.cpp release and the SHA-256 of each prebuilt Ubuntu CPU
   build. mcpelevator pins its own engine in its code; keep the two on the same release.
3. Make the signing key on your own machine. Commit only the public key, and back up the
   private key: losing it means every instance needs a new public key.

   ```sh
   python scripts/registry_tool.py keygen --private-key ~/keys/mcpelevator-registry.key
   ```
4. Copy the value in `keys/registry.pub` into mcpelevator, which embeds it.
5. Release, as above.

## Tool

`scripts/registry_tool.py` does all of the above. It needs Python 3.12+ with `cryptography`
and `jsonschema`. Its own tests run against a fake `llama-server`:

```sh
python -m unittest discover -s tests
```
