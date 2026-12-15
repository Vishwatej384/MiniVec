from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Create(Model):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    dim: int = Field(ge=1, le=65536)
    metric: Literal["dot", "cosine", "l2"] = "cosine"
    index: Literal["flat", "ivf", "hnsw"] = "flat"


class Data(Model):
    vector: list[FiniteFloat]
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class Item(Data):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")


class Query(Model):
    vector: list[FiniteFloat]
    k: int = Field(default=10, ge=1, le=10000)
    where: dict[str, JsonValue] = Field(default_factory=dict)
    strategy: Literal["pre", "post"] = "pre"
    effort: int | None = Field(default=None, ge=1, le=100000)
