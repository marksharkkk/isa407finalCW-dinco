# Original B inference source

These are the three source files used to produce the bundled frozen outputs.
They derive from the official DiNCo implementation, with local-parquet and local-
model-path engineering changes. Original environment and model IDs are recorded
in `environment.json`; original output hashes are in `../../data/inputs/manifest.json`.

The analysis reproduction command uses bundled numeric arrays and needs neither
these inference dependencies nor model downloads. No new language-model run is
part of the submission preparation.

Original inference selected the first 1,000 rows of each full split's NumPy
seed-17 permutation. The bundled JSONL preserves that order and each original
`source_index`. Do not shuffle those JSONL rows again when checking scores.

Public sources: DiNCo, Wang and Stengel-Eskin, arXiv:2509.25532; official
implementation https://github.com/victorwang37/dinco . Dataset: TriviaQA
`mandarjoshi/trivia_qa`, `rc.nocontext`. Model weights are obtained separately
from their published model IDs; no model weights are bundled.
