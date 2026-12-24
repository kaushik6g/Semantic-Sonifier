from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Items = Annotated[list[Label], Field(max_length=12)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Scene(Strict):
    scene_summary: Text
    primary_emotion: Label
    secondary_emotions: Items
    environment: Text
    visual_elements: Items = Field(min_length=1)
    energy_level: Score
    user_preferences_applied: Items
    contextual_tags: Items
    confidence: Score
    brief_explanation: Text


class Preferences(Strict):
    atmosphere: Label | None = None
    energy: Score | None = None
    genres: Items = []
    instruments: Items = []
    environment: Label | None = None
    description: Text | None = None


class Request(Strict):
    caption: Text
    mood_scores: dict[Label, Score] = Field(min_length=1, max_length=16)
    preferences: Preferences = Preferences()
    instruction: Text | None = None
    mode: Literal["legacy", "intelligent"] = "legacy"
    provider: Literal["ollama", "gemini"] | None = None
    rag: bool | None = None
    previous: Scene | None = None


class Document(Strict):
    id: Label
    source: Label
    text: Text
    score: float
    metadata: dict[str, str]


class Result(Strict):
    rule_prompt: str | None = None
    caption: Text
    mood_scores: dict[str, float]
    primary_mood: Label
    mode: Literal["legacy", "intelligent"] = "legacy"
    scene: Scene | None = None
    sources: list[Document] = []
    warnings: list[str] = []
    metrics: dict = {}
    evaluation: dict = {}
    refinements: list[dict] = []
    tools: list[dict] = []
