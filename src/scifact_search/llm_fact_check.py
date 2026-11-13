from typing import Literal, Self, TypedDict

from openai import OpenAI
from openai.types import ResponsesModel
from openai.types.shared.reasoning_effort import ReasoningEffort
from openai.types.shared_params.reasoning import Reasoning
from pydantic import BaseModel, ConfigDict, StrictInt, model_validator

from .models import Abstract, Sentence
from .retrieval.base import Retriever


class AbstractAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stance: Literal["SUPPORT", "CONTRADICT", "NEI"]
    sentence_indices: list[StrictInt]
    explanation: str

    @model_validator(mode="after")
    def check_stance(self) -> Self:
        if self.stance != "NEI" and not self.sentence_indices:
            raise ValueError(
                f"Stance must be NEI when sentence_indices is empty; got '{self.stance}'"
            )
        if self.sentence_indices and self.stance == "NEI":
            raise ValueError("Stance must not be NEI when sentences_indices has values")
        return self

    @model_validator(mode="after")
    def check_sentence_indices(self) -> Self:
        if any(s < 0 for s in self.sentence_indices):
            raise ValueError("Sentence indices must be >= 0")
        return self

    @model_validator(mode="after")
    def check_explanation(self) -> Self:
        self.explanation = self.explanation.strip()
        if not self.explanation:
            raise ValueError("Explanation may not be empty")
        return self


class AssessmentResult(TypedDict):
    stance: Literal["SUPPORT", "CONTRADICT", "NEI"]
    explanation: str
    evidence: tuple[Sentence, ...]


class VerifiedClaimResult(TypedDict):
    rank: int
    abstract: Abstract
    score: float
    assessment: AssessmentResult | None
    error: str | None


class VerifiedClaim(TypedDict):
    claim: str
    results: tuple[VerifiedClaimResult, ...]


def _build_prompt(claim: str, abstract: Abstract, use_examples: bool = False) -> str:
    shared_instructions = """
Assess the claim using only the target abstract. Choose SUPPORT if the abstract provides evidence for the claim as written. Choose CONTRADICT if it reports a finding incompatible with the claim. Choose NEI if the abstract leaves the claim unresolved. Pay attention to the population, outcome, and direction of the finding.
For SUPPORT or CONTRADICT, give the smallest set of numbered sentences that together justify the decision. For NEI, give an empty list of sentence indices and explain what information is missing. Return stance, sentence_indices, and a brief explanation. The title provides context. Only numbered sentences can be cited.
"""

    examples = """EXAMPLE 1
Claim: "Mitochondria play a major role in energy production."
Title: "Mitochondria: Dynamic Organelles in Disease, Aging, and Development"
Abstract:
    [0] "Mitochondria are the primary energy-generating system in most eukaryotic cells."
    [1] "Additionally, they participate in intermediary metabolism, calcium signaling, and apoptosis."
    [2] "Given these well-established functions, it might be expected that mitochondrial dysfunction would give rise to a simple and predictable set of defects in all tissues."
    [3] "However, mitochondrial dysfunction has pleiotropic effects in multicellular organisms."
    [4] "Clearly, much about the basic biology of mitochondria remains to be understood."
    [5] "Here we discuss recent work that suggests that the dynamics (fusion and fission) of these organelles is important in development and disease."
Response:
    {
        "stance": "SUPPORT",
        "sentence_indices": [0],
        "explanation": "The claim says mitochondria play a major role in energy production. Sentence 0 identifies them as the primary energy-generating system in most eukaryotic cells."
    }

EXAMPLE 2
Claim: "Cytochrome c is transferred from cytosol to the mitochondrial intermembrane space during apoptosis."
Title: "At the gates of death."
Abstract:
    [0] "Apoptosis that proceeds via the mitochondrial pathway involves mitochondrial outer membrane permeabilization (MOMP), responsible for the release of cytochrome c and other proteins of the mitochondrial intermembrane space."
    [1] "This essential step is controlled and mediated by proteins of the Bcl-2 family."
    [2] "The proapoptotic proteins Bax and Bak are required for MOMP, while the antiapoptotic Bcl-2 proteins, including Bcl-2, Bcl-xL, Mcl-1, and others, prevent MOMP."
    [3] "Different proapoptotic BH3-only proteins act to interfere with the function of the antiapoptotic Bcl-2 members and/or activate Bax and Bak."
    [4] "Here, we discuss an emerging view, proposed by Certo et al. in this issue of Cancer Cell, on how these interactions result in MOMP and apoptosis."
Response:
    {
        "stance": "CONTRADICT",
        "sentence_indices": [0],
        "explanation": "The claim says cytochrome c moves into the mitochondrial intermembrane space during apoptosis. Sentence 0 describes its release from that space. Direction determines the label."
    }

EXAMPLE 3
Claim: "Many transmembrane receptors transmit signals by long-range conformational changes in the association of alpha-helices across the plasma membrane."
Title: "Dynamic Helix Interactions in Transmembrane Signaling"
Abstract:
    [0] "Studying how protein transmembrane domains transmit signals across membranes is beset by unique challenges."
    [1] "Here, we discuss the circumstances that have led to success and reflect on what has been learned from these examples."
    [2] "Such efforts suggest that some of the most interesting properties of transmembrane helix interactions may be the least amenable to study by current techniques."
Response:
    {
        "stance": "NEI",
        "sentence_indices": [],
        "explanation": "The abstract discusses signaling across membranes but leaves unresolved whether many receptors use the specific long-range helix mechanism in the claim."
    }
"""

    target = f"""TARGET
Claim: "{claim}"
Title: "{abstract.title}"
Abstract:
""" + "\n".join(f'\t[{s.index}] "{s.text}"' for s in abstract.sentences)

    if use_examples:
        return shared_instructions + "\n" + examples + "\n" + target
    else:
        return shared_instructions + "\n" + target


def assess_abstract(
    claim: str,
    abstract: Abstract,
    client: OpenAI,
    model: ResponsesModel,
    effort: ReasoningEffort = "high",
    use_examples: bool = False,
) -> AssessmentResult:
    prompt = _build_prompt(claim, abstract, use_examples)
    response = client.responses.parse(
        model=model,
        input=prompt,
        text_format=AbstractAssessment,
        reasoning=Reasoning(effort=effort),
    )
    if response.status != "completed":
        raise ValueError(
            f"Status {response.status} returned for document {abstract.doc_id}"
        )
    assessment = response.output_parsed
    if assessment is None:
        raise ValueError(f"No assessment returned for document {abstract.doc_id}")
    invalid_indices = set(assessment.sentence_indices) - {
        s.index for s in abstract.sentences
    }
    if invalid_indices:
        raise ValueError(
            f"Document {abstract.doc_id} cited missing sentence indices {invalid_indices}"
        )
    return AssessmentResult(
        stance=assessment.stance,
        explanation=assessment.explanation,
        evidence=tuple(
            s for s in abstract.sentences if s.index in assessment.sentence_indices
        ),
    )


def verify_claim(
    claim: str,
    retriever: Retriever,
    client: OpenAI,
    model: ResponsesModel,
    *,
    top_k: int = 5,
    effort: ReasoningEffort = "high",
    use_examples: bool = False,
) -> VerifiedClaim:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    claim = claim.strip()
    if not claim:
        raise ValueError("claim must not be blank")

    search_results = retriever.search(claim, top_k=top_k)
    to_return = []
    for i, hit in enumerate(search_results, 1):
        try:
            assessment = assess_abstract(
                claim, hit.abstract, client, model, effort, use_examples
            )
        except ValueError as e:
            to_return.append(
                VerifiedClaimResult(
                    rank=i,
                    abstract=hit.abstract,
                    score=hit.score,
                    assessment=None,
                    error=str(e),
                )
            )
            continue
        to_return.append(
            VerifiedClaimResult(
                rank=i,
                abstract=hit.abstract,
                score=hit.score,
                assessment=assessment,
                error=None,
            )
        )
    return VerifiedClaim(claim=claim, results=tuple(to_return))


if __name__ == "__main__":
    from os import environ

    from .dataset import SciFactDataset

    d = SciFactDataset()
    openai_client = OpenAI(api_key=environ["OPENAI_API_KEY"])

    test_claim = d.claims["train"]["1333"].text
    test_abstract_support = d.abstracts["1649738"]
    test_abstract_nei = d.abstracts["14075252"]

    print("Expected response: SUPPORT")
    print(
        assess_abstract(
            test_claim, test_abstract_support, openai_client, "gpt-6.1-terra"
        )
    )
    print()
    print("Expected response: NEI")
    print(
        assess_abstract(test_claim, test_abstract_nei, openai_client, "gpt-6.1-terra")
    )
