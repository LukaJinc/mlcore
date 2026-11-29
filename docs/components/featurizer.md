# Featurizer

Turns raw items into model inputs, and (for generative models) back.

```python
class Featurizer(Component):
    output_kind: ClassVar[Literal["index", "vector", "graph", "tokens"]]
    def fit(self, items) -> None          # default: stateless
    def encode(self, item) -> Any         # abstract
    def decode(self, encoded) -> Any      # raises NotImplementedError unless overridden
```

`output_kind` tells downstream code what to expect, so model construction needs no
per-method branching: `"index"` feeds an embedding table, `"vector"` a linear
projection, `"graph"` a graph encoder, `"tokens"` a sequence model.

- Register featurizers in a `Registry[Featurizer]` per role (peptide, organism, ...).
- `fit` must be given **training items only**. Fitting on validation or test data leaks.
- Fitted state (vocabulary, scaler statistics) is stored by overriding
  `to_artifact_dict`/`from_artifact_dict`; the artifact then rebuilds through
  `Registry.from_artifact` with no per-method code.
- Generative models need `decode` (token ids or latent vector back to a sequence or
  structure). Encode-only featurizers are fine for discriminative work.

`Featurizer` is deliberately thin: `core` ships no concrete featurizer, because every
useful one depends on a domain library.
