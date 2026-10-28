# akinate

An Akinator-style guesser for DS340. It keeps a Bayesian belief over ~2,000 famous people, places and things,
picks questions by expected information gain, and treats LLM labels as noisy annotators that are
calibrated against Wikidata, McRae and AllenAI 20Q.

```
uv sync
make pilot   # build the 100-entity pilot corpus (first run queries Wikidata, reruns are offline)
make test
```

- Design and tickets: [`planning/`](planning/00-architecture-overview.md)
- Working conventions and repo map: [`CLAUDE.md`](CLAUDE.md)
- Experiment log: [`experiments/`](experiments/README.md)
