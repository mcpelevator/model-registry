"""The registry's data model. schema/registry.schema.json is generated from these classes.

Every field is data: nothing here becomes a command line, a host, a port, a key or a file
path on an mcpelevator instance.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic.json_schema import models_json_schema

SCHEMA_VERSION = 1

Id = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{1,63}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
HttpsUrl = Annotated[str, StringConstraints(pattern=r"^https://[^\s]+$", max_length=2048)]
PlainText = Annotated[str, StringConstraints(min_length=1, max_length=200,
                                             pattern=r"^[^<>\u0000-\u001f]+$")]
Build = Annotated[int, Field(ge=1)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class HfFile(Strict):
    """A file in a Hugging Face model repository, pinned to a commit."""

    repo: Annotated[str, StringConstraints(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")]
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")] = Field(
        description="The commit the file is taken from, never a branch name.")
    filename: Annotated[str, StringConstraints(
        max_length=200,
        pattern=r"^[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)*\.gguf$")]


class License(Strict):
    name: PlainText
    url: HttpsUrl


class Entry(Strict):
    """A file under entries/."""

    id: Id
    name: PlainText
    good_for: PlainText
    parameters: Annotated[str, StringConstraints(pattern=r"^[0-9]+(\.[0-9]+)?[BM]$")]
    quantization: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_]{1,16}$")]
    hf: HfFile
    size_bytes: Annotated[int, Field(ge=1)]
    sha256: Sha256
    context_length: Annotated[int, Field(
        ge=512, description="The model's maximum context, in tokens.")]
    default_context: Annotated[int, Field(
        ge=512, description="The context mcpelevator uses unless the instance setting caps it "
                            "lower. At most context_length.")]
    min_ram_bytes: Annotated[int, Field(
        ge=1, description="Free RAM needed to run at default_context.")]
    license: License
    chat_template: Annotated[str | None, Field(
        max_length=65536,
        description="Jinja chat template text, or null to use the one in the GGUF. mcpelevator "
                    "writes it to a file it names itself.")]
    disable_thinking: bool = Field(
        description='Send chat_template_kwargs {"enable_thinking": false} with each request.')
    min_engine_build: Build | None = Field(
        default=None,
        description="The oldest llama.cpp build (the N in bN) that runs this model. Optional in an "
                    "entry: the build step fills it with the oldest build a passing check used.")

    @model_validator(mode="after")
    def _context_fits(self) -> Entry:
        if self.default_context > self.context_length:
            raise ValueError("default_context is larger than context_length")
        return self


class Model(Entry):
    """An entry as published, stamped from a passing check report."""

    min_engine_build: Build
    verified_at: AwareDatetime
    verified_engine_build: Build


class Withdrawal(Strict):
    id: Id
    sha256: Sha256
    reason: PlainText


def listing_problems(entries: Iterable[Entry], withdrawn: Iterable[Withdrawal]) -> list[str]:
    """Rules across entries: unique id and sha256, nothing withdrawn still listed."""
    problems: list[str] = []
    seen: dict[str, set[str]] = {"id": set(), "sha256": set()}
    for entry in entries:
        for key, values in seen.items():
            value = getattr(entry, key)
            if value in values:
                problems.append(f"{key} {value} is used by more than one entry")
            values.add(value)
    for item in withdrawn:
        if item.sha256 in seen["sha256"]:
            problems.append(f"{item.id} is withdrawn but still listed")
    return problems


class Registry(Strict):
    """The signed document mcpelevator reads."""

    schema_version: Literal[1]
    sequence: Annotated[int, Field(
        ge=1, description="Rises with every published version. mcpelevator refuses a registry "
                          "lower than the copy it holds.")]
    generated_at: AwareDatetime
    expires_at: AwareDatetime = Field(
        description="After this time mcpelevator allows no new downloads from this copy.")
    models: list[Model]
    withdrawn: list[Withdrawal] = Field(
        description="Models pulled from the registry. An instance that downloaded one refuses "
                    "to start it.")

    @model_validator(mode="after")
    def _listing(self) -> Registry:
        if problems := listing_problems(self.models, self.withdrawn):
            raise ValueError("; ".join(problems))
        return self


class EngineAsset(Strict):
    name: str
    url: HttpsUrl
    size_bytes: Annotated[int, Field(ge=1)]
    sha256: Sha256


class Engine(Strict):
    """engine.json: the llama.cpp release the checks run on (not part of the registry)."""

    repository: str
    tag: str
    build_tag: str
    build: Build
    assets: dict[Literal["x64", "arm64"], EngineAsset]


def json_schema() -> dict:
    _, schema = models_json_schema([(Entry, "validation"), (Registry, "validation")],
                                   ref_template="#/$defs/{model}")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://github.com/mcpelevator/model-registry/schema/registry.schema.json",
        "title": "mcpelevator model registry",
        "description": (
            "Generated from scripts/registry_models.py (python scripts/registry_tool.py schema); "
            "do not edit by hand. The document is a Registry; each file under entries/ is an "
            "Entry. Not expressible here and checked by the tool: default_context <= "
            "context_length, unique id and sha256, no withdrawn sha256 still listed, an entry's "
            "file name is its id."),
        "$ref": "#/$defs/Registry",
        "$defs": schema["$defs"],
    }

