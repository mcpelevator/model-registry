`registry.pub` goes here: the base64 of the maintainer's raw 32-byte Ed25519 public key,
written by `python scripts/registry_tool.py keygen --private-key <path outside the repo>`.
mcpelevator embeds the same value. The private key never enters this repository.
